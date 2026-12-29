use std::path::{Path, PathBuf};
use tokshard::encode::{encode, EncodeConfig};
use tokshard::shard::ShardReader;
use tokshard::verify::{verify, VerifyOpts};
use tokshard::Dtype;

fn vendor(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../vendor/tokenizers")
        .join(name)
}

/// Deterministic pseudo-text with unicode, whitespace and code-like lines; ~`n` docs in 3 jsonl.zst files.
fn make_input(dir: &Path, n: usize) {
    make_input_opt(dir, n, true)
}

fn make_input_opt(dir: &Path, n: usize, special_literal: bool) {
    std::fs::create_dir_all(dir.join("documents")).unwrap();
    let words = [
        "fn",
        "let",
        "mut",
        "hello",
        "world",
        "tokenizer",
        "caf\u{e9}",
        "\u{4e16}\u{754c}",
        "\u{1F600}",
        "    ",
        "\n",
        "<|endoftext|>",
        "x_1",
        "::",
        "{}",
        "\t",
    ];
    let mut x = 12345u64;
    let mut rnd = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let per = n.div_ceil(3);
    for f in 0..3 {
        let mut s = String::new();
        for i in f * per..((f + 1) * per).min(n) {
            let len = 1 + (rnd() % 400) as usize;
            let mut t = String::new();
            for _ in 0..len {
                let w = words[(rnd() % words.len() as u64) as usize];
                t.push_str(if !special_literal && w.starts_with("<|") {
                    "<|x|>"
                } else {
                    w
                });
                if rnd() % 3 == 0 {
                    t.push(' ');
                }
            }
            let src = ["code", "web", "math"][i % 3];
            s.push_str(
                &serde_json::json!({"id": format!("doc{i:05}"), "text": t, "source": src})
                    .to_string(),
            );
            s.push('\n');
        }
        std::fs::write(
            dir.join(format!("documents/part-{f}.jsonl.zst")),
            zstd::encode_all(s.as_bytes(), 3).unwrap(),
        )
        .unwrap();
    }
}

fn cfg(inp: &Path, out: &Path, tok: &str) -> EncodeConfig {
    let mut c = EncodeConfig::new(vec![inp.join("documents")], vendor(tok), out.to_path_buf());
    c.shard_tokens = 20_000;
    c
}

fn have(tok: &str) -> bool {
    let ok = vendor(tok).exists();
    if !ok {
        eprintln!("SKIP: {tok} not vendored");
    }
    ok
}

#[test]
fn uint16_and_uint32_paths() {
    let td = tempfile::tempdir().unwrap();
    make_input(td.path(), 300);
    for (tok, dt, vocab) in [
        ("gpt2_tokenizer.json", Dtype::U16, 50257usize),
        ("deepseek_v3_tokenizer.json", Dtype::U32, 128815),
    ] {
        if !have(tok) {
            continue;
        }
        let out = td.path().join(format!("out_{}", dt.name()));
        let (m, _) = encode(&cfg(td.path(), &out, tok)).unwrap();
        assert_eq!(m.dtype, dt);
        assert!(m.vocab_size >= vocab - 100 && (dt == Dtype::U16) == (m.vocab_size <= 65536));
        assert!(m.shards.len() > 1);
        assert_eq!(m.total_docs, 300);
        assert_eq!(m.per_source.len(), 3);
        // raw npy: magic, header multiple of 64, size = header + n * width
        let p = out.join(&m.shards[0].name);
        let b = std::fs::read(&p).unwrap();
        assert_eq!(&b[..6], b"\x93NUMPY");
        let (d, n, off) = tokshard::npy::parse_header(&b).unwrap();
        assert_eq!((d, n), (dt, m.shards[0].n_tokens));
        assert_eq!(off % 64, 0);
        assert_eq!(b.len(), off + n as usize * dt.width());
        // EOS terminates every doc
        let mut r = ShardReader::open(&p, None).unwrap();
        let all = r.read_range(0, n as usize).unwrap();
        let idx = tokshard::verify::read_idx(&out.join(&m.shards[0].idx)).unwrap();
        for (_, o, l, _) in idx {
            assert_eq!(all[(o + l - 1) as usize], m.eos_id.unwrap());
        }
        let rep = verify(&VerifyOpts {
            dir: out,
            tokenizer: None,
            inputs: vec![],
            sample: 100,
            encoder: None,
        })
        .unwrap();
        assert!(rep.ok(), "{:?}", rep);
        assert_eq!(rep.roundtrip_ok, 100);
    }
}

#[test]
fn deterministic_across_thread_counts() {
    if !have("gpt2_tokenizer.json") {
        return;
    }
    let td = tempfile::tempdir().unwrap();
    make_input(td.path(), 400);
    let mut sigs = Vec::new();
    for th in [1usize, 3, 8] {
        let out = td.path().join(format!("t{th}"));
        let mut c = cfg(td.path(), &out, "gpt2_tokenizer.json");
        c.threads = th;
        let (m, _) = encode(&c).unwrap();
        let idx: Vec<_> = m
            .shards
            .iter()
            .map(|s| (s.sha256.clone(), s.idx_sha256.clone(), s.n_tokens))
            .collect();
        sigs.push(idx);
    }
    assert_eq!(sigs[0], sigs[1]);
    assert_eq!(sigs[0], sigs[2]);
    // also with compression
    let mut zs = Vec::new();
    for th in [1usize, 8] {
        let out = td.path().join(format!("z{th}"));
        let mut c = cfg(td.path(), &out, "gpt2_tokenizer.json");
        c.threads = th;
        c.compress = true;
        c.frame_tokens = 1024;
        let (m, _) = encode(&c).unwrap();
        zs.push(
            m.shards
                .iter()
                .map(|s| s.sha256.clone())
                .collect::<Vec<_>>(),
        );
    }
    assert_eq!(zs[0], zs[1]);
}

#[test]
fn compressed_random_read_matches_plain() {
    for tok in ["gpt2_tokenizer.json", "deepseek_v3_tokenizer.json"] {
        if !have(tok) {
            continue;
        }
        let td = tempfile::tempdir().unwrap();
        make_input(td.path(), 300);
        let (mp, _) = encode(&cfg(td.path(), &td.path().join("plain"), tok)).unwrap();
        let mut c = cfg(td.path(), &td.path().join("zst"), tok);
        c.compress = true;
        c.frame_tokens = 1000; // not a power of two on purpose
        let (mz, _) = encode(&c).unwrap();
        assert_eq!(mp.shards.len(), mz.shards.len());
        let mut x = 99u64;
        for (sp, sz) in mp.shards.iter().zip(&mz.shards) {
            assert_eq!(
                sp.raw_sha256, sz.raw_sha256,
                "raw payload must be identical"
            );
            assert!(sz.name.ends_with(".tok.zst"));
            let mut rp = ShardReader::open(&td.path().join("plain").join(&sp.name), None).unwrap();
            let mut rz =
                ShardReader::open(&td.path().join("zst").join(&sz.name), Some(mz.dtype)).unwrap();
            assert_eq!(rp.n_tokens, rz.n_tokens);
            let n = rp.n_tokens;
            // boundaries, frame edges, random ranges (incl. spanning many frames), then backwards seeks
            let mut cases: Vec<(u64, usize)> = vec![
                (0, 1),
                (0, n as usize),
                (n - 1, 1),
                (n / 2, (n / 2) as usize),
                (999, 2),
                (1000, 1000),
                (1999, 1002),
                (n - 5, 5),
            ];
            for _ in 0..200 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let s = x % n;
                let l = ((x >> 20) % 5000).min(n - s) as usize;
                cases.push((s, l));
            }
            for (s, l) in cases.into_iter().filter(|&(s, l)| s + l as u64 <= n) {
                assert_eq!(
                    rp.read_range(s, l).unwrap(),
                    rz.read_range(s, l).unwrap(),
                    "range {s}+{l}"
                );
            }
            assert!(rz.read_range(n, 1).is_err());
        }
        let rep = verify(&VerifyOpts {
            dir: td.path().join("zst"),
            tokenizer: None,
            inputs: vec![],
            sample: 50,
            encoder: None,
        })
        .unwrap();
        assert!(rep.ok(), "{:?}", rep);
    }
}

#[test]
fn verify_detects_corruption_and_keep_ids() {
    if !have("gpt2_tokenizer.json") {
        return;
    }
    let td = tempfile::tempdir().unwrap();
    make_input(td.path(), 120);
    let mut c = cfg(td.path(), &td.path().join("out"), "gpt2_tokenizer.json");
    let keep: String = (0..120)
        .filter(|i| i % 2 == 0)
        .map(|i| format!("doc{i:05}\n"))
        .collect();
    std::fs::write(td.path().join("keep.txt"), keep).unwrap();
    c.keep_ids = Some(td.path().join("keep.txt"));
    let (m, _) = encode(&c).unwrap();
    assert_eq!(m.total_docs, 60);
    let p = td.path().join("out").join(&m.shards[0].name);
    let mut b = std::fs::read(&p).unwrap();
    let k = b.len() - 10;
    b[k] ^= 0xff;
    std::fs::write(&p, b).unwrap();
    let rep = verify(&VerifyOpts {
        dir: td.path().join("out"),
        tokenizer: None,
        inputs: vec![],
        sample: 10,
        encoder: None,
    })
    .unwrap();
    assert!(!rep.ok());
    assert!(rep.errors.iter().any(|e| e.contains("sha256 mismatch")));
}

/// rust-gems `bpe` core must produce exactly the ids of HF `tokenizers` (no special-token literals in text).
#[cfg(feature = "bpe-rs")]
#[test]
fn bpe_encoder_matches_tokenizers() {
    for tok in ["gpt2_tokenizer.json", "deepseek_v3_tokenizer.json"] {
        if !have(tok) {
            continue;
        }
        let td = tempfile::tempdir().unwrap();
        make_input_opt(td.path(), 200, false);
        let (a, _) = encode(&cfg(td.path(), &td.path().join("a"), tok)).unwrap();
        let mut c = cfg(td.path(), &td.path().join("b"), tok);
        c.encoder = "bpe".into();
        let (b, _) = encode(&c).unwrap();
        let ra: Vec<_> = a.shards.iter().map(|s| &s.raw_sha256).collect();
        let rb: Vec<_> = b.shards.iter().map(|s| &s.raw_sha256).collect();
        assert_eq!(ra, rb, "{tok}");
    }
}
