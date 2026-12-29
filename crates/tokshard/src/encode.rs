//! Parallel tokenization -> shards. Output is a pure function of (inputs order, tokenizer, config):
//! batches are tokenized with rayon's order-preserving `par_iter().map().collect()` and appended
//! sequentially; shards are cut on document boundaries once `shard_tokens` is reached.
use crate::dolma::{expand_inputs, for_each_doc, Doc};
use crate::enc::{make_encoder, TokEncoder, EOS_CANDIDATES};
use crate::manifest::{Manifest, ShardInfo, SourceStat};
use crate::shard::{shard_file_name, ShardWriter, WriterOpts};
use crate::{sha256_file, Dtype};
use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{BTreeMap, HashSet};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::mpsc::sync_channel;
use std::time::Instant;

#[derive(Clone, Debug)]
pub enum Eos {
    Auto,
    Id(u32),
    Token(String),
    None,
}

#[derive(Clone, Debug)]
pub struct EncodeConfig {
    pub inputs: Vec<PathBuf>,
    pub tokenizer: PathBuf,
    pub out: PathBuf,
    pub encoder: String,
    pub eos: Eos,
    pub shard_tokens: u64,
    pub keep_ids: Option<PathBuf>,
    pub threads: usize,
    pub compress: bool,
    pub frame_tokens: u64,
    pub zstd_level: i32,
    pub dtype: Option<Dtype>,
    pub max_docs: Option<u64>,
}

impl EncodeConfig {
    pub fn new(inputs: Vec<PathBuf>, tokenizer: PathBuf, out: PathBuf) -> Self {
        Self {
            inputs,
            tokenizer,
            out,
            encoder: "tokenizers".into(),
            eos: Eos::Auto,
            shard_tokens: 256_000_000,
            keep_ids: None,
            threads: 0,
            compress: false,
            frame_tokens: 65_536,
            zstd_level: 3,
            dtype: None,
            max_docs: None,
        }
    }
}

#[derive(Serialize)]
struct IdxLine<'a> {
    id: &'a str,
    offset: u64,
    length: u64,
    source: &'a str,
    bytes: u64,
}

#[derive(Debug, Clone)]
pub struct EncodeStats {
    pub total_tokens: u64,
    pub total_docs: u64,
    pub text_bytes: u64,
    pub tokenize_secs: f64,
    pub wall_secs: f64,
    pub threads: usize,
}

pub fn resolve_eos(e: &dyn TokEncoder, eos: &Eos) -> Result<Option<u32>> {
    Ok(match eos {
        Eos::None => None,
        Eos::Id(i) => Some(*i),
        Eos::Token(t) => Some(
            e.token_to_id(t)
                .ok_or_else(|| anyhow!("eos token {t:?} not in tokenizer"))?,
        ),
        Eos::Auto => {
            let found = EOS_CANDIDATES.iter().find_map(|t| e.token_to_id(t));
            Some(found.ok_or_else(|| anyhow!("no EOS token found among {EOS_CANDIDATES:?}; pass --eos-id/--eos-token/--no-eos"))?)
        }
    })
}

struct CurShard {
    w: ShardWriter,
    idx: BufWriter<std::fs::File>,
    idx_name: String,
    name: String,
    n_docs: u64,
}

pub fn encode(cfg: &EncodeConfig) -> Result<(Manifest, EncodeStats)> {
    let t_wall = Instant::now();
    std::fs::create_dir_all(&cfg.out)?;
    let enc = make_encoder(&cfg.encoder, &cfg.tokenizer)?;
    let vocab = enc.vocab_size();
    let dtype = cfg.dtype.unwrap_or_else(|| Dtype::auto(vocab));
    let eos = resolve_eos(enc.as_ref(), &cfg.eos)?;
    if let Some(e) = eos {
        if e as usize >= vocab.max(1) && dtype == Dtype::U16 && e > u16::MAX as u32 {
            bail!("eos id {e} does not fit uint16");
        }
    }
    let files = expand_inputs(&cfg.inputs)?;
    if files.is_empty() {
        bail!("no input documents found");
    }
    let keep: Option<HashSet<String>> = match &cfg.keep_ids {
        Some(p) => Some(
            std::fs::read_to_string(p)
                .with_context(|| format!("read {}", p.display()))?
                .lines()
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty())
                .collect(),
        ),
        None => None,
    };
    let threads = if cfg.threads == 0 {
        rayon::current_num_threads()
    } else {
        cfg.threads
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;

    // reader thread: bounded queue of doc batches (<= 2048 docs or ~16 MB text)
    let (tx, rx) = sync_channel::<Result<Vec<Doc>>>(4);
    let files2 = files.clone();
    let max_docs = cfg.max_docs;
    let reader = std::thread::spawn(move || {
        let mut batch: Vec<Doc> = Vec::new();
        let mut bytes = 0usize;
        let mut n = 0u64;
        let mut res: Result<()> = Ok(());
        'outer: for f in &files2 {
            let r = for_each_doc(f, |d| {
                if let Some(k) = &keep {
                    if !k.contains(&d.id) {
                        return Ok(true);
                    }
                }
                if let Some(m) = max_docs {
                    if n >= m {
                        return Ok(false);
                    }
                }
                n += 1;
                bytes += d.text.len();
                batch.push(d);
                if batch.len() >= 2048 || bytes >= 16 << 20 {
                    let b = std::mem::take(&mut batch);
                    bytes = 0;
                    if tx.send(Ok(b)).is_err() {
                        return Ok(false);
                    }
                }
                Ok(true)
            });
            if let Err(e) = r {
                res = Err(e);
                break 'outer;
            }
            if max_docs.map_or(false, |m| n >= m) {
                break;
            }
        }
        if let Err(e) = res {
            let _ = tx.send(Err(e));
        } else if !batch.is_empty() {
            let _ = tx.send(Ok(batch));
        }
    });

    let wopts = WriterOpts {
        dtype,
        compress: cfg.compress,
        frame_tokens: cfg.frame_tokens,
        zstd_level: cfg.zstd_level,
    };
    let mut shards: Vec<ShardInfo> = Vec::new();
    let mut per_source: BTreeMap<String, SourceStat> = BTreeMap::new();
    let (mut total_tokens, mut total_docs, mut text_bytes) = (0u64, 0u64, 0u64);
    let mut cur: Option<CurShard> = None;
    let mut tok_secs = 0f64;

    let finish = |c: CurShard, shards: &mut Vec<ShardInfo>| -> Result<()> {
        let mut idx = c.idx;
        idx.flush()?;
        drop(idx);
        let f = c.w.finish()?;
        let idx_path = cfg.out.join(&c.idx_name);
        shards.push(ShardInfo {
            name: c.name,
            idx: c.idx_name,
            n_tokens: f.n_tokens,
            n_docs: c.n_docs,
            sha256: f.sha256,
            raw_sha256: f.raw_sha256,
            idx_sha256: sha256_file(&idx_path)?,
            file_bytes: f.file_bytes,
            compressed: cfg.compress,
        });
        Ok(())
    };

    for batch in rx {
        let batch = batch?;
        let t0 = Instant::now();
        let toks: Vec<Vec<u32>> = pool.install(|| {
            batch
                .par_iter()
                .map(|d| enc.encode(&d.text))
                .collect::<Result<Vec<_>>>()
        })?;
        tok_secs += t0.elapsed().as_secs_f64();
        for (d, mut ids) in batch.iter().zip(toks) {
            if let Some(e) = eos {
                ids.push(e);
            }
            if cur.is_none() {
                let i = shards.len();
                let name = shard_file_name(i, cfg.compress);
                let idx_name = format!("shard_{i:05}.idx.jsonl");
                let w = ShardWriter::create(&cfg.out.join(&name), &wopts)?;
                let idx = BufWriter::new(std::fs::File::create(cfg.out.join(&idx_name))?);
                cur = Some(CurShard {
                    w,
                    idx,
                    idx_name,
                    name,
                    n_docs: 0,
                });
            }
            let c = cur.as_mut().unwrap();
            let src = d.source.as_deref().unwrap_or("unknown");
            let line = IdxLine {
                id: &d.id,
                offset: c.w.n_tokens,
                length: ids.len() as u64,
                source: src,
                bytes: d.text.len() as u64,
            };
            serde_json::to_writer(&mut c.idx, &line)?;
            c.idx.write_all(b"\n")?;
            c.w.push(&ids)?;
            c.n_docs += 1;
            let s = per_source.entry(src.to_string()).or_default();
            s.tokens += ids.len() as u64;
            s.docs += 1;
            s.text_bytes += d.text.len() as u64;
            total_tokens += ids.len() as u64;
            total_docs += 1;
            text_bytes += d.text.len() as u64;
            if c.w.n_tokens >= cfg.shard_tokens {
                finish(cur.take().unwrap(), &mut shards)?;
            }
        }
    }
    reader
        .join()
        .map_err(|_| anyhow!("reader thread panicked"))?;
    if let Some(c) = cur.take() {
        finish(c, &mut shards)?;
    }

    let m = Manifest {
        format_version: 1,
        tokenizer_file: std::fs::canonicalize(&cfg.tokenizer)?
            .to_string_lossy()
            .into(),
        tokenizer_sha256: sha256_file(&cfg.tokenizer)?,
        vocab_size: vocab,
        dtype,
        eos_id: eos,
        encoder: enc.name().into(),
        shard_target_tokens: cfg.shard_tokens,
        compressed: cfg.compress,
        frame_tokens: cfg.compress.then_some(cfg.frame_tokens),
        zstd_level: cfg.compress.then_some(cfg.zstd_level),
        total_tokens,
        total_docs,
        total_text_bytes: text_bytes,
        per_source,
        inputs: files
            .iter()
            .map(|p| {
                std::fs::canonicalize(p)
                    .unwrap_or(p.clone())
                    .to_string_lossy()
                    .into()
            })
            .collect(),
        shards,
    };
    std::fs::write(
        cfg.out.join("manifest.json"),
        serde_json::to_vec_pretty(&m)?,
    )?;
    let stats = EncodeStats {
        total_tokens,
        total_docs,
        text_bytes,
        tokenize_secs: tok_secs,
        wall_secs: t_wall.elapsed().as_secs_f64(),
        threads,
    };
    Ok((m, stats))
}
