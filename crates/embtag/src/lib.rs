//! embtag: Dolma documents -> multilingual-e5-small (int8 ONNX via `ort`) -> linear heads -> attribute files.
//! Preprocessing is a byte-for-byte port of classifiers/v2/embed.py + common.prep.
use anyhow::{anyhow, bail, Context, Result};
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Tensor;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tokenizers::Tokenizer;

pub const DIM: usize = 384;
pub const PAD_ID: u32 = 1;

#[derive(Clone, Debug)]
pub struct Config {
    pub model: PathBuf,
    pub tokenizer: PathBuf,
    pub heads_dir: PathBuf,
    pub prefix: String,
    pub max_len: usize,
    pub max_chars: usize,
    pub batch: usize,
    pub chunk: usize,
    pub workers: usize,
    pub intra_threads: usize,
    pub coreml: bool,
}

/// python `prep`: replace '\n' by ' ' and keep the first `max_chars` characters.
pub fn prep(t: &str, max_chars: usize) -> String {
    let s = t.replace('\n', " ");
    match s.char_indices().nth(max_chars) {
        Some((i, _)) => s[..i].to_string(),
        None => s,
    }
}

/// Mean pooling over valid tokens then L2 normalisation. `h` is [B, L, DIM] row-major, `mask` is [B, L] (0/1).
pub fn pool_normalize(h: &[f32], mask: &[i64], b: usize, l: usize) -> Vec<[f32; DIM]> {
    (0..b)
        .map(|r| {
            let mut acc = [0f32; DIM];
            let mut n = 0f32;
            for t in 0..l {
                if mask[r * l + t] != 0 {
                    n += 1.0;
                    let row = &h[(r * l + t) * DIM..(r * l + t + 1) * DIM];
                    for d in 0..DIM {
                        acc[d] += row[d];
                    }
                }
            }
            let mut nrm = 0f32;
            for d in 0..DIM {
                acc[d] /= n;
                nrm += acc[d] * acc[d];
            }
            let nrm = nrm.sqrt();
            for d in 0..DIM {
                acc[d] /= nrm;
            }
            acc
        })
        .collect()
}

#[derive(Clone, Debug)]
pub struct Head {
    pub w: Vec<f32>,
    pub b: f32,
}
impl Head {
    pub fn score(&self, e: &[f32; DIM]) -> f32 {
        // f64 accumulation: closest to sklearn's float64 decision_function on float32 inputs
        let mut s = self.b as f64;
        for d in 0..DIM {
            s += self.w[d] as f64 * e[d] as f64;
        }
        s as f32
    }
}

/// Load `w` (384) and `b` (1) from an sklearn-exported .npz.
pub fn load_head(path: &Path) -> Result<Head> {
    let mut z =
        npyz::npz::NpzArchive::open(path).with_context(|| format!("open {}", path.display()))?;
    let w: Vec<f32> = z
        .by_name("w")?
        .ok_or_else(|| anyhow!("no w in {}", path.display()))?
        .into_vec()?;
    let b: Vec<f32> = z
        .by_name("b")?
        .ok_or_else(|| anyhow!("no b in {}", path.display()))?
        .into_vec()?;
    if w.len() != DIM || b.len() != 1 {
        bail!(
            "bad head shapes in {}: w={} b={}",
            path.display(),
            w.len(),
            b.len()
        );
    }
    Ok(Head { w, b: b[0] })
}

#[derive(Clone, Debug)]
pub struct Heads {
    pub edu: Head,
    pub llm: Head,
    pub boil: Head,
}
impl Heads {
    pub fn load(dir: &Path) -> Result<Self> {
        Ok(Heads {
            edu: load_head(&dir.join("emb_head_edu6.npz"))?,
            llm: load_head(&dir.join("emb_head_llm.npz"))?,
            boil: load_head(&dir.join("emb_head_boil.npz"))?,
        })
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Attrs {
    pub e5_edu: f32,
    pub e5_llm_likely: f32,
    pub e5_boilerplate: f32,
}
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct AttrRow {
    pub id: String,
    pub attributes: Attrs,
}

fn build_session(
    env: &ort::environment::Environment,
    cfg: &Config,
) -> std::result::Result<Session, String> {
    let e = |x: &dyn std::fmt::Display| x.to_string();
    let mut b = Session::builder(env).map_err(|x| e(&x))?;
    b = b
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(|x| e(&x))?;
    b = b.with_intra_threads(cfg.intra_threads).map_err(|x| e(&x))?;
    if !cfg.coreml {
        b = b
            .with_execution_providers([ort::ep::CPU::default().build()])
            .map_err(|x| e(&x))?;
    }
    #[cfg(feature = "coreml")]
    if cfg.coreml {
        b = b
            .with_execution_providers([ort::ep::CoreML::default().build()])
            .map_err(|x| e(&x))?;
    }
    #[cfg(not(feature = "coreml"))]
    if cfg.coreml {
        return Err("built without --features coreml".into());
    }
    b.commit_from_file(&cfg.model).map_err(|x| e(&x))
}

pub struct Embedder {
    _env: ort::environment::Environment,
    tok: Tokenizer,
    sessions: Vec<Mutex<Session>>,
    pool: rayon::ThreadPool,
    needs_tti: bool,
    cfg: Config,
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Stats {
    pub docs: usize,
    pub tokens: usize,
    pub tokenize_s: f64,
    pub infer_s: f64,
}

impl Embedder {
    pub fn new(cfg: &Config) -> Result<Self> {
        let mut tok =
            Tokenizer::from_file(&cfg.tokenizer).map_err(|e| anyhow!("tokenizer: {e}"))?;
        tok.with_truncation(Some(tokenizers::TruncationParams {
            max_length: cfg.max_len,
            ..Default::default()
        }))
        .map_err(|e| anyhow!("{e}"))?;
        tok.with_padding(None); // we pad ourselves to the batch max, like embed.py
        let workers = cfg.workers.max(1);
        static ENV: std::sync::OnceLock<ort::environment::Environment> = std::sync::OnceLock::new();
        if ENV.get().is_none() {
            let e = ort::environment::init()
                .with_name("embtag")
                .build()
                .map_err(|e| anyhow!("{e}"))?;
            let _ = ENV.set(e);
        }
        let env = ENV.get().unwrap().clone();
        let mut sessions = Vec::new();
        let mut needs_tti = false;
        for _ in 0..workers {
            let s = build_session(&env, cfg).map_err(|e| anyhow!("onnx session: {e}"))?;
            needs_tti = s.inputs().iter().any(|i| i.name() == "token_type_ids");
            sessions.push(Mutex::new(s));
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()?;
        Ok(Embedder {
            _env: env,
            tok,
            sessions,
            pool,
            needs_tti,
            cfg: cfg.clone(),
        })
    }

    /// Embed texts; result[i] corresponds to texts[i] regardless of internal length sorting / threading.
    pub fn embed(&self, texts: &[String], st: &mut Stats) -> Result<Vec<[f32; DIM]>> {
        let t0 = std::time::Instant::now();
        let encs: Vec<Vec<u32>> = self.pool.install(|| {
            texts
                .par_iter()
                .map(|t| {
                    let p = format!("{}{}", self.cfg.prefix, prep(t, self.cfg.max_chars));
                    self.tok
                        .encode_fast(p.as_str(), true)
                        .map(|e| e.get_ids().to_vec())
                        .map_err(|e| anyhow!("{e}"))
                })
                .collect::<Result<Vec<_>>>()
        })?;
        st.tokenize_s += t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        let mut order: Vec<usize> = (0..texts.len()).collect();
        order.sort_by_key(|&i| (encs[i].len(), i)); // stable & deterministic
        let batches: Vec<&[usize]> = order.chunks(self.cfg.batch.max(1)).collect();
        let res: Vec<Result<Vec<(usize, [f32; DIM])>>> = self.pool.install(|| {
            batches
                .par_iter()
                .map(|idx| {
                    let l = idx.iter().map(|&j| encs[j].len()).max().unwrap();
                    let b = idx.len();
                    let mut ids = vec![PAD_ID as i64; b * l];
                    let mut am = vec![0i64; b * l];
                    for (r, &j) in idx.iter().enumerate() {
                        for (t, &x) in encs[j].iter().enumerate() {
                            ids[r * l + t] = x as i64;
                            am[r * l + t] = 1;
                        }
                    }
                    let si = rayon::current_thread_index().unwrap_or(0) % self.sessions.len();
                    let mut sess = self.sessions[si].lock().unwrap();
                    let mut inputs = ort::inputs! {
                        "input_ids" => Tensor::from_array(([b, l], ids))?,
                        "attention_mask" => Tensor::from_array(([b, l], am.clone()))?,
                    };
                    if self.needs_tti {
                        inputs.push((
                            "token_type_ids".into(),
                            Tensor::from_array(([b, l], vec![0i64; b * l]))?.into(),
                        ));
                    }
                    let out = sess.run(inputs)?;
                    let (shape, data) = out[0].try_extract_tensor::<f32>()?;
                    if shape.len() != 3 || shape[2] as usize != DIM {
                        bail!("unexpected output shape {:?}", shape);
                    }
                    let e = pool_normalize(data, &am, b, l);
                    Ok(idx.iter().copied().zip(e).collect())
                })
                .collect()
        });
        let mut out = vec![[0f32; DIM]; texts.len()];
        for r in res {
            for (i, e) in r? {
                out[i] = e;
            }
        }
        st.infer_s += t1.elapsed().as_secs_f64();
        st.docs += texts.len();
        st.tokens += encs.iter().map(|e| e.len()).sum::<usize>();
        Ok(out)
    }
}

#[derive(Deserialize)]
struct DocIn {
    id: String,
    text: String,
}

pub fn open_lines(p: &Path) -> Result<Box<dyn BufRead>> {
    let f = std::fs::File::open(p).with_context(|| format!("open {}", p.display()))?;
    if p.extension().map(|e| e == "zst").unwrap_or(false) {
        Ok(Box::new(BufReader::with_capacity(
            1 << 20,
            zstd::stream::read::Decoder::new(f)?,
        )))
    } else {
        Ok(Box::new(BufReader::new(f)))
    }
}

/// Expand files/dirs (recursive, sorted) into *.jsonl.zst / *.jsonl paths.
pub fn collect_inputs(inputs: &[PathBuf]) -> Result<Vec<PathBuf>> {
    fn walk(p: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
        if p.is_dir() {
            let mut v: Vec<_> = std::fs::read_dir(p)?
                .collect::<std::io::Result<Vec<_>>>()?
                .into_iter()
                .map(|e| e.path())
                .collect();
            v.sort();
            for c in v {
                walk(&c, out)?;
            }
        } else {
            let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if n.ends_with(".jsonl.zst") || n.ends_with(".jsonl") {
                out.push(p.to_path_buf());
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    for i in inputs {
        walk(i, &mut out)?;
    }
    Ok(out)
}

/// Process one documents file -> attribute file. Returns number of docs written.
pub fn tag_file(
    emb: &Embedder,
    heads: &Heads,
    input: &Path,
    output: &Path,
    max_docs: Option<usize>,
    st: &mut Stats,
) -> Result<usize> {
    if let Some(d) = output.parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = output.with_extension("tmp");
    let mut enc = zstd::stream::write::Encoder::new(std::fs::File::create(&tmp)?, 3)?;
    let rd = open_lines(input)?;
    let mut n = 0usize;
    let mut buf: Vec<DocIn> = Vec::new();
    let flush = |buf: &mut Vec<DocIn>, enc: &mut dyn Write, st: &mut Stats| -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let texts: Vec<String> = buf.iter().map(|d| d.text.clone()).collect();
        let es = emb.embed(&texts, st)?;
        for (d, e) in buf.drain(..).zip(es) {
            let row = AttrRow {
                id: d.id,
                attributes: Attrs {
                    e5_edu: heads.edu.score(&e),
                    e5_llm_likely: heads.llm.score(&e),
                    e5_boilerplate: heads.boil.score(&e),
                },
            };
            serde_json::to_writer(&mut *enc, &row)?;
            enc.write_all(b"\n")?;
        }
        Ok(())
    };
    for line in rd.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        if max_docs.map(|m| n >= m).unwrap_or(false) {
            break;
        }
        buf.push(
            serde_json::from_str(&line)
                .with_context(|| format!("bad json line {} in {}", n, input.display()))?,
        );
        n += 1;
        if buf.len() >= emb.cfg.chunk {
            flush(&mut buf, &mut enc, st)?;
        }
    }
    flush(&mut buf, &mut enc, st)?;
    enc.finish()?.flush()?;
    std::fs::rename(&tmp, output)?;
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prep_replaces_newlines_and_truncates_by_chars() {
        assert_eq!(prep("a\nb", 5000), "a b");
        assert_eq!(prep("日本語テキスト", 3), "日本語");
    }

    #[test]
    fn pooling_ignores_padding_and_normalises() {
        // batch of 2, L=3; row 0 has 2 valid tokens, row 1 has 3
        let mut h = vec![0f32; 2 * 3 * DIM];
        for t in 0..3 {
            h[(0 * 3 + t) * DIM] = [3.0, 1.0, 1000.0][t]; // padded token (t=2) must be ignored
            h[(1 * 3 + t) * DIM + 1] = 2.0;
        }
        h[(0 * 3) * DIM + 1] = 4.0; // row0 token0 dim1
        let mask = vec![1, 1, 0, 1, 1, 1];
        let e = pool_normalize(&h, &mask, 2, 3);
        // row0 mean: dim0 = (3+1)/2 = 2, dim1 = 4/2 = 2 -> normalised (0.7071, 0.7071)
        assert!((e[0][0] - 0.70710678).abs() < 1e-6 && (e[0][1] - 0.70710678).abs() < 1e-6);
        assert!((e[1][1] - 1.0).abs() < 1e-6 && e[1][0].abs() < 1e-6);
        for r in &e {
            let n: f32 = r.iter().map(|x| x * x).sum();
            assert!((n - 1.0).abs() < 1e-5);
        }
    }

    fn root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    #[test]
    fn npz_head_loads() {
        let h = load_head(&root().join("classifiers/v2/models/emb_head_llm.npz")).unwrap();
        assert_eq!(h.w.len(), DIM);
        assert!(h.w.iter().any(|x| *x != 0.0));
        let mut e = [0f32; DIM];
        e[0] = 1.0;
        assert!((h.score(&e) - (h.w[0] + h.b)).abs() < 1e-6);
    }

    fn cfg() -> Config {
        let md = root().join("classifiers/v2/emb/e5s");
        Config {
            model: md.join("onnx/model_int8.onnx"),
            tokenizer: md.join("tokenizer.json"),
            heads_dir: root().join("classifiers/v2/models"),
            prefix: "query: ".into(),
            max_len: 512,
            max_chars: 5000,
            batch: 16,
            chunk: 1024,
            workers: 1,
            intra_threads: 4,
            coreml: false,
        }
    }

    #[test]
    fn end_to_end_5_docs() {
        let c = cfg();
        let heads = Heads::load(&c.heads_dir).unwrap();
        let emb = Embedder::new(&c).unwrap();
        let input = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/docs5.jsonl.zst");
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("attributes/embtag/docs5.jsonl.zst");
        let mut st = Stats::default();
        let n = tag_file(&emb, &heads, &input, &out, None, &mut st).unwrap();
        assert_eq!(n, 5);
        let rows: Vec<AttrRow> = open_lines(&out)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(&l.unwrap()).unwrap())
            .collect();
        let ins: Vec<String> = open_lines(&input)
            .unwrap()
            .lines()
            .map(|l| {
                serde_json::from_str::<serde_json::Value>(&l.unwrap()).unwrap()["id"]
                    .as_str()
                    .unwrap()
                    .to_string()
            })
            .collect();
        assert_eq!(rows.iter().map(|r| r.id.clone()).collect::<Vec<_>>(), ins); // input order preserved
        assert!(rows
            .iter()
            .all(|r| r.attributes.e5_llm_likely.is_finite() && r.attributes.e5_edu.abs() < 10.0));
        // deterministic across worker/thread layout when batches are the same
        let mut c2 = c.clone();
        c2.workers = 2;
        c2.intra_threads = 2;
        let emb2 = Embedder::new(&c2).unwrap();
        let out2 = dir.path().join("o2/docs5.jsonl.zst");
        tag_file(&emb2, &heads, &input, &out2, None, &mut Stats::default()).unwrap();
        let rows2: Vec<AttrRow> = open_lines(&out2)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(&l.unwrap()).unwrap())
            .collect();
        for (a, b) in rows.iter().zip(&rows2) {
            assert!((a.attributes.e5_llm_likely - b.attributes.e5_llm_likely).abs() < 1e-4);
        }
    }
}
