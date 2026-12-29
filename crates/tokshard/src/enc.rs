//! Encoder abstraction. Default: HF `tokenizers`. Optional (feature `bpe-rs`): rust-gems `bpe`.
use anyhow::{anyhow, Result};
use std::path::Path;
use tokenizers::Tokenizer;

pub trait TokEncoder: Sync + Send {
    fn name(&self) -> &'static str;
    fn encode(&self, text: &str) -> Result<Vec<u32>>;
    fn decode(&self, ids: &[u32]) -> Result<String>;
    fn vocab_size(&self) -> usize;
    fn token_to_id(&self, tok: &str) -> Option<u32>;
}

pub struct HfEncoder {
    pub tok: Tokenizer,
}

impl HfEncoder {
    pub fn from_file(path: &Path) -> Result<Self> {
        let mut tok =
            Tokenizer::from_file(path).map_err(|e| anyhow!("load {}: {e}", path.display()))?;
        tok.with_truncation(None).map_err(|e| anyhow!("{e}"))?;
        tok.with_padding(None);
        Ok(Self { tok })
    }
}

impl TokEncoder for HfEncoder {
    fn name(&self) -> &'static str {
        "tokenizers"
    }
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let e = self
            .tok
            .encode_fast(text, false)
            .map_err(|e| anyhow!("{e}"))?;
        Ok(e.get_ids().to_vec())
    }
    fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tok.decode(ids, false).map_err(|e| anyhow!("{e}"))
    }
    fn vocab_size(&self) -> usize {
        self.tok.get_vocab_size(true)
    }
    fn token_to_id(&self, tok: &str) -> Option<u32> {
        self.tok.token_to_id(tok)
    }
}

/// Build an encoder by name ("tokenizers" | "bpe").
pub fn make_encoder(kind: &str, tokenizer_json: &Path) -> Result<Box<dyn TokEncoder>> {
    match kind {
        "tokenizers" => Ok(Box::new(HfEncoder::from_file(tokenizer_json)?)),
        #[cfg(feature = "bpe-rs")]
        "bpe" => Ok(Box::new(bpe_alt::BpeEncoder::from_hf_json(tokenizer_json)?)),
        #[cfg(not(feature = "bpe-rs"))]
        "bpe" => Err(anyhow!(
            "built without the `bpe-rs` feature (cargo build --features bpe-rs)"
        )),
        other => Err(anyhow!("unknown encoder {other}")),
    }
}

pub const EOS_CANDIDATES: &[&str] = &[
    "<|endoftext|>",
    "<｜end▁of▁sentence｜>",
    "<|end_of_text|>",
    "</s>",
    "<|im_end|>",
];

#[cfg(feature = "bpe-rs")]
pub mod bpe_alt;
