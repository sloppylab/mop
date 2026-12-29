//! tokshard: Dolma `documents/*.jsonl.zst` -> training token shards.
//!
//! * [`encode`]  : tokenize (rayon, deterministic order) and write shards + idx + manifest
//! * [`shard`]   : shard writer / random-access reader (plain `.npy` or zstd-seekable `.tok.zst`)
//! * [`verify`]  : re-hash shards, check idx, round-trip sample docs
//! * [`enc`]     : encoder abstraction (HF `tokenizers`; optional rust-gems `bpe`)

pub mod dolma;
pub mod enc;
pub mod encode;
pub mod manifest;
pub mod npy;
pub mod shard;
pub mod verify;

use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;

/// Token storage width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Dtype {
    #[serde(rename = "uint16")]
    U16,
    #[serde(rename = "uint32")]
    U32,
}

impl Dtype {
    pub fn width(self) -> usize {
        match self {
            Dtype::U16 => 2,
            Dtype::U32 => 4,
        }
    }
    pub fn npy_descr(self) -> &'static str {
        match self {
            Dtype::U16 => "<u2",
            Dtype::U32 => "<u4",
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Dtype::U16 => "uint16",
            Dtype::U32 => "uint32",
        }
    }
    /// uint16 iff every id (< vocab) fits in 16 bits.
    pub fn auto(vocab_size: usize) -> Dtype {
        if vocab_size <= 65536 {
            Dtype::U16
        } else {
            Dtype::U32
        }
    }
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn sha256_file(path: &Path) -> anyhow::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(&h.finalize()))
}
