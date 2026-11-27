use crate::Dtype;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ShardInfo {
    pub name: String,
    pub idx: String,
    pub n_tokens: u64,
    pub n_docs: u64,
    /// sha256 of the file exactly as stored on disk
    pub sha256: String,
    /// sha256 of the raw little-endian token bytes (== npy payload; for .zst the decompressed stream)
    pub raw_sha256: String,
    pub idx_sha256: String,
    pub file_bytes: u64,
    pub compressed: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct SourceStat {
    pub tokens: u64,
    pub docs: u64,
    pub text_bytes: u64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Manifest {
    pub format_version: u32,
    pub tokenizer_file: String,
    pub tokenizer_sha256: String,
    pub vocab_size: usize,
    pub dtype: Dtype,
    pub eos_id: Option<u32>,
    pub encoder: String,
    pub shard_target_tokens: u64,
    pub compressed: bool,
    pub frame_tokens: Option<u64>,
    pub zstd_level: Option<i32>,
    pub total_tokens: u64,
    pub total_docs: u64,
    pub total_text_bytes: u64,
    pub per_source: BTreeMap<String, SourceStat>,
    pub inputs: Vec<String>,
    pub shards: Vec<ShardInfo>,
}
