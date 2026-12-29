use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;
use tokshard::encode::{encode, EncodeConfig, Eos};
use tokshard::shard::ShardReader;
use tokshard::verify::{load_manifest, verify, VerifyOpts};
use tokshard::Dtype;

#[derive(Parser)]
#[command(
    name = "tokshard",
    about = "Dolma documents -> token shards (.npy / zstd-seekable)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Tokenize Dolma documents/*.jsonl[.zst] into shards + idx + manifest.json
    Encode {
        /// files or directories (recursive) of Dolma documents; order = shard order
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// tokenizers | bpe (needs --features bpe-rs)
        #[arg(long, default_value = "tokenizers")]
        encoder: String,
        #[arg(long)]
        eos_id: Option<u32>,
        #[arg(long)]
        eos_token: Option<String>,
        #[arg(long)]
        no_eos: bool,
        /// target tokens per shard (cut on doc boundary)
        #[arg(long, default_value_t = 256_000_000)]
        shard_tokens: u64,
        /// file with one doc id per line; other docs are skipped
        #[arg(long)]
        keep_ids: Option<PathBuf>,
        /// 0 = all cores
        #[arg(long, default_value_t = 0)]
        threads: usize,
        /// write zstd-seekable shards (.tok.zst) instead of .npy
        #[arg(long)]
        compress: bool,
        /// tokens per zstd frame (seek granularity)
        #[arg(long, default_value_t = 65536)]
        frame_tokens: u64,
        #[arg(long, default_value_t = 3)]
        zstd_level: i32,
        /// auto | u16 | u32
        #[arg(long, default_value = "auto")]
        dtype: String,
        #[arg(long)]
        max_docs: Option<u64>,
    },
    /// Re-hash shards vs manifest, check idx, round-trip a sample of docs to text
    Verify {
        dir: PathBuf,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// original Dolma inputs (default: paths recorded in the manifest)
        #[arg(long)]
        input: Vec<PathBuf>,
        #[arg(long, default_value_t = 200)]
        sample: usize,
    },
    /// Print a token range of a shard (random access; works on .npy and .tok.zst)
    Cat {
        /// output dir containing manifest.json
        dir: PathBuf,
        #[arg(long, default_value_t = 0)]
        shard: usize,
        #[arg(long, default_value_t = 0)]
        start: u64,
        #[arg(long, default_value_t = 64)]
        len: usize,
        /// decode to text with the manifest tokenizer
        #[arg(long)]
        text: bool,
        /// write raw little-endian tokens to stdout
        #[arg(long)]
        raw: bool,
    },
    /// Random-read benchmark on one shard
    BenchRead {
        dir: PathBuf,
        #[arg(long, default_value_t = 0)]
        shard: usize,
        #[arg(long, default_value_t = 2000)]
        reads: usize,
        #[arg(long, default_value_t = 2048)]
        len: usize,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Encode {
            inputs,
            tokenizer,
            out,
            encoder,
            eos_id,
            eos_token,
            no_eos,
            shard_tokens,
            keep_ids,
            threads,
            compress,
            frame_tokens,
            zstd_level,
            dtype,
            max_docs,
        } => {
            let mut c = EncodeConfig::new(inputs, tokenizer, out.clone());
            c.encoder = encoder;
            c.eos = if no_eos {
                Eos::None
            } else if let Some(i) = eos_id {
                Eos::Id(i)
            } else if let Some(t) = eos_token {
                Eos::Token(t)
            } else {
                Eos::Auto
            };
            c.shard_tokens = shard_tokens;
            c.keep_ids = keep_ids;
            c.threads = threads;
            c.compress = compress;
            c.frame_tokens = frame_tokens;
            c.zstd_level = zstd_level;
            c.max_docs = max_docs;
            c.dtype = match dtype.as_str() {
                "auto" => None,
                "u16" => Some(Dtype::U16),
                "u32" => Some(Dtype::U32),
                o => bail!("bad --dtype {o}"),
            };
            let (m, s) = encode(&c)?;
            let disk: u64 = m.shards.iter().map(|x| x.file_bytes).sum();
            eprintln!(
                "encoded {} docs, {} tokens ({} text bytes, {:.2} B/tok) -> {} shards, dtype {}, {} bytes on disk",
                m.total_docs,
                m.total_tokens,
                m.total_text_bytes,
                m.total_text_bytes as f64 / m.total_tokens.max(1) as f64,
                m.shards.len(),
                m.dtype.name(),
                disk
            );
            eprintln!(
                "tokenize {:.2}s on {} threads = {:.0} tok/s total, {:.0} tok/s/thread; wall {:.2}s ({:.0} tok/s end-to-end)",
                s.tokenize_secs,
                s.threads,
                s.total_tokens as f64 / s.tokenize_secs,
                s.total_tokens as f64 / s.tokenize_secs / s.threads as f64,
                s.wall_secs,
                s.total_tokens as f64 / s.wall_secs
            );
            println!("{}", out.join("manifest.json").display());
        }
        Cmd::Verify {
            dir,
            tokenizer,
            input,
            sample,
        } => {
            let r = verify(&VerifyOpts {
                dir,
                tokenizer,
                inputs: input,
                sample,
                encoder: None,
            })?;
            println!("shards checked: {}", r.shards_checked);
            println!(
                "docs sampled: {}  round-trip ok: {}  missing: {}  mismatches: {}",
                r.docs_sampled,
                r.roundtrip_ok,
                r.roundtrip_missing,
                r.mismatches.len()
            );
            for e in r.errors.iter().chain(r.mismatches.iter()).take(20) {
                println!("FAIL {e}");
            }
            if !r.ok() {
                std::process::exit(1);
            }
            println!("OK");
        }
        Cmd::Cat {
            dir,
            shard,
            start,
            len,
            text,
            raw,
        } => {
            let m = load_manifest(&dir)?;
            let s = m
                .shards
                .get(shard)
                .ok_or_else(|| anyhow::anyhow!("no shard {shard}"))?;
            let mut r = ShardReader::open(&dir.join(&s.name), Some(m.dtype))?;
            let len = len.min(r.n_tokens.saturating_sub(start) as usize);
            let ids = r.read_range(start, len)?;
            if raw {
                let mut o = std::io::stdout().lock();
                for t in ids {
                    match m.dtype {
                        Dtype::U16 => o.write_all(&(t as u16).to_le_bytes())?,
                        Dtype::U32 => o.write_all(&t.to_le_bytes())?,
                    }
                }
            } else if text {
                let e = tokshard::enc::make_encoder(&m.encoder, &PathBuf::from(&m.tokenizer_file))?;
                println!("{}", e.decode(&ids)?);
            } else {
                println!(
                    "{}",
                    ids.iter()
                        .map(|t| t.to_string())
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            }
        }
        Cmd::BenchRead {
            dir,
            shard,
            reads,
            len,
        } => {
            let m = load_manifest(&dir)?;
            let s = &m.shards[shard];
            let mut r = ShardReader::open(&dir.join(&s.name), Some(m.dtype))?;
            let mut x = 0x9E3779B97F4A7C15u64;
            let span = r.n_tokens.saturating_sub(len as u64).max(1);
            let t0 = Instant::now();
            let mut sum = 0u64;
            for _ in 0..reads {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let v = r.read_range(x % span, len)?;
                sum = sum.wrapping_add(v[0] as u64);
            }
            let dt = t0.elapsed().as_secs_f64();
            let raw = s.n_tokens * m.dtype.width() as u64;
            println!(
                "{reads} random reads x {len} tokens in {dt:.3}s: {:.0} reads/s, {:.1} Mtok/s, {:.1} us/read (checksum {sum}); file {} B vs raw {raw} B (ratio {:.3})",
                reads as f64 / dt,
                reads as f64 * len as f64 / dt / 1e6,
                dt / reads as f64 * 1e6,
                s.file_bytes,
                raw as f64 / s.file_bytes as f64
            );
        }
    }
    Ok(())
}
