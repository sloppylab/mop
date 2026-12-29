//! Alternative encoder: HF `tokenizers` pre-tokenizer (regex split + ByteLevel) + rust-gems `bpe` merge core.
//!
//! The `bpe` crate does NOT read tokenizer.json or merge ranks: it takes a plain dictionary
//! (token bytes, id = position) and reverse-engineers the merge table from token structure.
//! It also has no pre-tokenizer. So we (1) rebuild the dictionary from the byte-level vocab of
//! tokenizer.json (inverting GPT-2's bytes->unicode map), (2) split text with the tokenizer's own
//! pre-tokenizer, (3) BPE-encode each split with `bpe`. Added/special tokens are not recognised in text.
use super::TokEncoder;
use anyhow::{anyhow, bail, Result};
use bpe::byte_pair_encoding::BytePairEncoding;
use std::collections::HashMap;
use std::path::Path;
use tokenizers::tokenizer::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer};
use tokenizers::Tokenizer;

pub struct BpeEncoder {
    tok: Tokenizer,
    bpe: BytePairEncoding,
    char_to_byte: HashMap<char, u8>,
    id_map: Vec<u32>,
    rev: HashMap<u32, u32>,
    total_vocab: usize,
    specials: Vec<(String, u32)>,
}

fn bytes_to_unicode() -> Vec<char> {
    let mut bs: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = vec![' '; 256];
    for (b, c) in bs.iter().zip(cs) {
        out[*b as usize] = char::from_u32(c).unwrap();
    }
    out
}

impl BpeEncoder {
    pub fn from_hf_json(path: &Path) -> Result<Self> {
        let mut tok = Tokenizer::from_file(path).map_err(|e| anyhow!("{e}"))?;
        tok.with_truncation(None).map_err(|e| anyhow!("{e}"))?;
        tok.with_padding(None);
        let j: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        if j["model"].get("type").map_or(false, |t| t != "BPE") {
            bail!("model type is not BPE");
        }
        let b2u = bytes_to_unicode();
        let char_to_byte: HashMap<char, u8> =
            b2u.iter().enumerate().map(|(b, c)| (*c, b as u8)).collect();
        let vocab = j["model"]["vocab"]
            .as_object()
            .ok_or_else(|| anyhow!("no vocab"))?;
        // byte-level tokens in id order; non-byte-level entries (special tokens) are skipped and the
        // dictionary index is mapped back to the real id (the bpe crate numbers tokens by position).
        let mut ents: Vec<(u32, Vec<u8>)> = Vec::new();
        let special_ids: std::collections::HashSet<u64> = j["added_tokens"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter(|t| t["special"] == true)
                    .map(|t| t["id"].as_u64().unwrap())
                    .collect()
            })
            .unwrap_or_default();
        for (t, id) in vocab {
            if special_ids.contains(&id.as_u64().unwrap()) {
                continue;
            }
            let bytes: Option<Vec<u8>> = t.chars().map(|c| char_to_byte.get(&c).copied()).collect();
            if let Some(b) = bytes {
                ents.push((id.as_u64().unwrap() as u32, b));
            }
        }
        ents.sort_by_key(|e| e.0);
        let id_map: Vec<u32> = ents.iter().map(|e| e.0).collect();
        let rev: HashMap<u32, u32> = id_map
            .iter()
            .enumerate()
            .map(|(i, r)| (*r, i as u32))
            .collect();
        let toks: Vec<Vec<u8>> = ents.into_iter().map(|e| e.1).collect();
        let n_base = toks.len();
        let t2 = toks;
        let bpe = std::panic::catch_unwind(move || BytePairEncoding::from_dictionary(t2, None))
            .map_err(|_| {
                anyhow!("bpe crate rejected this vocabulary (a token does not encode to itself)")
            })?;
        let specials = j["added_tokens"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|t| {
                        (
                            t["content"].as_str().unwrap().to_string(),
                            t["id"].as_u64().unwrap() as u32,
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        let total_vocab = tok.get_vocab_size(true);
        let _ = n_base;
        Ok(Self {
            tok,
            bpe,
            char_to_byte,
            id_map,
            rev,
            total_vocab,
            specials,
        })
    }
}

impl TokEncoder for BpeEncoder {
    fn name(&self) -> &'static str {
        "bpe"
    }
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut p = PreTokenizedString::from(text);
        if let Some(pt) = self.tok.get_pre_tokenizer() {
            pt.pre_tokenize(&mut p).map_err(|e| anyhow!("{e}"))?;
        }
        let mut out = Vec::with_capacity(text.len() / 3);
        let mut buf: Vec<u8> = Vec::new();
        for (s, _, _) in p.get_splits(OffsetReferential::Original, OffsetType::Byte) {
            buf.clear();
            for c in s.chars() {
                buf.push(
                    *self
                        .char_to_byte
                        .get(&c)
                        .ok_or_else(|| anyhow!("pre-tokenizer output is not byte-level"))?,
                );
            }
            out.extend(
                self.bpe
                    .encode_via_backtracking(&buf)
                    .into_iter()
                    .map(|d| self.id_map[d as usize]),
            );
        }
        Ok(out)
    }
    fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes = Vec::new();
        for &i in ids {
            if let Some(&d) = self.rev.get(&i) {
                bytes.extend_from_slice(self.bpe.token_bytes(d));
            } else if let Some((s, _)) = self.specials.iter().find(|(_, id)| *id == i) {
                bytes.extend_from_slice(s.as_bytes());
            } else {
                bail!("unknown id {i}");
            }
        }
        Ok(String::from_utf8(bytes)?)
    }
    fn vocab_size(&self) -> usize {
        self.total_vocab
    }
    fn token_to_id(&self, tok: &str) -> Option<u32> {
        self.tok.token_to_id(tok)
    }
}
