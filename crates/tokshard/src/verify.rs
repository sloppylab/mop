//! Verify: re-hash shards vs manifest, check idx consistency, round-trip a sample of docs.
use crate::dolma::{expand_inputs, for_each_doc};
use crate::enc::make_encoder;
use crate::manifest::Manifest;
use crate::sha256_file;
use crate::shard::ShardReader;
use anyhow::{Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Deserialize, Clone)]
struct Idx {
    id: String,
    offset: u64,
    length: u64,
    #[allow(dead_code)]
    source: String,
}

#[derive(Default, Debug)]
pub struct VerifyReport {
    pub errors: Vec<String>,
    pub shards_checked: usize,
    pub docs_sampled: usize,
    pub roundtrip_ok: usize,
    pub roundtrip_missing: usize,
    pub mismatches: Vec<String>,
}

impl VerifyReport {
    pub fn ok(&self) -> bool {
        self.errors.is_empty() && self.mismatches.is_empty()
    }
}

pub struct VerifyOpts {
    pub dir: PathBuf,
    pub tokenizer: Option<PathBuf>,
    /// original Dolma inputs; default = manifest.inputs
    pub inputs: Vec<PathBuf>,
    pub sample: usize,
    pub encoder: Option<String>,
}

pub fn load_manifest(dir: &Path) -> Result<Manifest> {
    let p = dir.join("manifest.json");
    Ok(serde_json::from_slice(
        &std::fs::read(&p).with_context(|| format!("read {}", p.display()))?,
    )?)
}

pub fn read_idx(path: &Path) -> Result<Vec<(String, u64, u64, String)>> {
    let s = std::fs::read_to_string(path)?;
    s.lines()
        .filter(|l| !l.is_empty())
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l)?;
            Ok((
                v["id"].as_str().unwrap_or("").to_string(),
                v["offset"].as_u64().unwrap_or(0),
                v["length"].as_u64().unwrap_or(0),
                v["source"].as_str().unwrap_or("").to_string(),
            ))
        })
        .collect()
}

pub fn verify(o: &VerifyOpts) -> Result<VerifyReport> {
    let m = load_manifest(&o.dir)?;
    let mut r = VerifyReport::default();
    let tokp = o
        .tokenizer
        .clone()
        .unwrap_or_else(|| PathBuf::from(&m.tokenizer_file));
    if sha256_file(&tokp)? != m.tokenizer_sha256 {
        r.errors.push(format!(
            "tokenizer sha256 differs from manifest ({})",
            tokp.display()
        ));
    }
    let (mut tot_tok, mut tot_docs) = (0u64, 0u64);
    // doc locator: id -> (shard idx, offset, length); sample picked evenly across all docs
    let mut all: Vec<(usize, Idx)> = Vec::new();
    for (si, s) in m.shards.iter().enumerate() {
        let p = o.dir.join(&s.name);
        r.shards_checked += 1;
        match sha256_file(&p) {
            Ok(h) if h == s.sha256 => {}
            Ok(h) => r
                .errors
                .push(format!("{}: sha256 mismatch {h} != {}", s.name, s.sha256)),
            Err(e) => r.errors.push(format!("{}: {e}", s.name)),
        }
        match sha256_file(&o.dir.join(&s.idx)) {
            Ok(h) if h == s.idx_sha256 => {}
            _ => r.errors.push(format!("{}: idx sha256 mismatch", s.idx)),
        }
        // raw payload hash + size via the reader (covers decompression for .zst)
        match ShardReader::open(&p, Some(m.dtype)) {
            Ok(mut rd) => {
                if rd.n_tokens != s.n_tokens {
                    r.errors.push(format!(
                        "{}: n_tokens {} != manifest {}",
                        s.name, rd.n_tokens, s.n_tokens
                    ));
                }
                let mut h = Sha256::new();
                let mut pos = 0u64;
                while pos < rd.n_tokens {
                    let n = ((rd.n_tokens - pos) as usize).min(1 << 20);
                    let v = rd.read_range(pos, n)?;
                    for t in v {
                        match m.dtype {
                            crate::Dtype::U16 => h.update((t as u16).to_le_bytes()),
                            crate::Dtype::U32 => h.update(t.to_le_bytes()),
                        }
                    }
                    pos += n as u64;
                }
                if crate::hex(&h.finalize()) != s.raw_sha256 {
                    r.errors
                        .push(format!("{}: raw payload sha256 mismatch", s.name));
                }
            }
            Err(e) => r.errors.push(format!("{}: open: {e}", s.name)),
        }
        // idx consistency
        let idx: Vec<Idx> = std::fs::read_to_string(o.dir.join(&s.idx))?
            .lines()
            .filter(|l| !l.is_empty())
            .map(|l| serde_json::from_str(l).map_err(anyhow::Error::from))
            .collect::<Result<_>>()?;
        let mut pos = 0u64;
        for d in &idx {
            if d.offset != pos {
                r.errors.push(format!(
                    "{}: doc {} offset {} != expected {pos}",
                    s.idx, d.id, d.offset
                ));
                break;
            }
            pos += d.length;
        }
        if pos != s.n_tokens || idx.len() as u64 != s.n_docs {
            r.errors.push(format!(
                "{}: idx totals ({pos} tok, {} docs) != manifest ({}, {})",
                s.idx,
                idx.len(),
                s.n_tokens,
                s.n_docs
            ));
        }
        tot_tok += s.n_tokens;
        tot_docs += s.n_docs;
        all.extend(idx.into_iter().map(|d| (si, d)));
    }
    if tot_tok != m.total_tokens || tot_docs != m.total_docs {
        r.errors.push(format!(
            "manifest totals ({}, {}) != sum of shards ({tot_tok}, {tot_docs})",
            m.total_tokens, m.total_docs
        ));
    }
    // EOS check on every doc end would need reads; sample covers it below.
    let n = all.len();
    let k = o.sample.min(n);
    let picks: Vec<usize> = (0..k).map(|i| i * n / k.max(1)).collect();
    let want: HashMap<String, (usize, Idx)> = picks
        .iter()
        .map(|&i| (all[i].1.id.clone(), all[i].clone()))
        .collect();
    r.docs_sampled = want.len();
    if want.is_empty() {
        return Ok(r);
    }
    let enc = make_encoder(o.encoder.as_deref().unwrap_or(&m.encoder), &tokp)?;
    let inputs: Vec<PathBuf> = if o.inputs.is_empty() {
        m.inputs.iter().map(PathBuf::from).collect()
    } else {
        o.inputs.clone()
    };
    let files = expand_inputs(&inputs)?;
    let mut readers: HashMap<usize, ShardReader> = HashMap::new();
    let mut seen = 0usize;
    for f in files {
        for_each_doc(&f, |d| {
            if let Some((si, ix)) = want.get(&d.id) {
                seen += 1;
                let rd = match readers.entry(*si) {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::hash_map::Entry::Vacant(e) => e.insert(ShardReader::open(
                        &o.dir.join(&m.shards[*si].name),
                        Some(m.dtype),
                    )?),
                };
                let mut ids = rd.read_range(ix.offset, ix.length as usize)?;
                if let Some(e) = m.eos_id {
                    if ids.last() == Some(&e) {
                        ids.pop();
                    } else {
                        r.mismatches
                            .push(format!("{}: last token is not EOS", d.id));
                    }
                }
                match enc.decode(&ids) {
                    Ok(t) if t == d.text => r.roundtrip_ok += 1,
                    Ok(t) => r.mismatches.push(format!(
                        "{}: decode != original text (orig {} bytes, decoded {} bytes)",
                        d.id,
                        d.text.len(),
                        t.len()
                    )),
                    Err(e) => r.mismatches.push(format!("{}: decode error {e}", d.id)),
                }
            }
            Ok(true)
        })?;
    }
    r.roundtrip_missing = want.len() - seen;
    if r.roundtrip_missing > 0 {
        r.errors.push(format!(
            "{} sampled docs not found in original inputs",
            r.roundtrip_missing
        ));
    }
    Ok(r)
}
