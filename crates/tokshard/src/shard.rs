//! Shard writer + random-access reader.
//!
//! Plain shard : `shard_XXXXX.npy`      (128-byte npy header + LE uint16/uint32 payload)
//! Compressed  : `shard_XXXXX.tok.zst`  (zstd seekable format, payload = raw LE tokens, no npy header)
use crate::{npy, sha256_file, Dtype};
use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

pub struct WriterOpts {
    pub dtype: Dtype,
    pub compress: bool,
    pub frame_tokens: u64,
    pub zstd_level: i32,
}

enum Sink {
    Plain(BufWriter<File>),
    Zst(zeekstd::Encoder<'static, BufWriter<File>>),
}

pub struct ShardWriter {
    pub path: PathBuf,
    opts_dtype: Dtype,
    sink: Option<Sink>,
    raw_hash: Sha256,
    pub n_tokens: u64,
    buf: Vec<u8>,
}

pub struct Finished {
    pub n_tokens: u64,
    pub sha256: String,
    pub raw_sha256: String,
    pub file_bytes: u64,
}

pub fn shard_file_name(i: usize, compress: bool) -> String {
    if compress {
        format!("shard_{i:05}.tok.zst")
    } else {
        format!("shard_{i:05}.npy")
    }
}

impl ShardWriter {
    pub fn create(path: &Path, o: &WriterOpts) -> Result<Self> {
        let f = File::create(path).with_context(|| format!("create {}", path.display()))?;
        let mut bw = BufWriter::with_capacity(1 << 20, f);
        let sink = if o.compress {
            let fs = zeekstd::FrameSizePolicy::Uncompressed(
                o.frame_tokens as u32 * o.dtype.width() as u32,
            );
            let enc = zeekstd::EncodeOptions::new()
                .frame_size_policy(fs)
                .compression_level(o.zstd_level)
                .into_encoder(bw)?;
            Sink::Zst(enc)
        } else {
            bw.write_all(&npy::header(o.dtype, 0))?; // placeholder, rewritten in finish()
            Sink::Plain(bw)
        };
        Ok(Self {
            path: path.to_path_buf(),
            opts_dtype: o.dtype,
            sink: Some(sink),
            raw_hash: Sha256::new(),
            n_tokens: 0,
            buf: Vec::new(),
        })
    }

    pub fn push(&mut self, ids: &[u32]) -> Result<()> {
        self.buf.clear();
        match self.opts_dtype {
            Dtype::U16 => {
                for &t in ids {
                    if t > u16::MAX as u32 {
                        bail!("token id {t} does not fit uint16");
                    }
                    self.buf.extend_from_slice(&(t as u16).to_le_bytes());
                }
            }
            Dtype::U32 => {
                for &t in ids {
                    self.buf.extend_from_slice(&t.to_le_bytes());
                }
            }
        }
        self.raw_hash.update(&self.buf);
        match self.sink.as_mut().unwrap() {
            Sink::Plain(w) => w.write_all(&self.buf)?,
            Sink::Zst(e) => e.write_all(&self.buf)?,
        }
        self.n_tokens += ids.len() as u64;
        Ok(())
    }

    pub fn finish(mut self) -> Result<Finished> {
        match self.sink.take().unwrap() {
            Sink::Plain(mut w) => {
                w.flush()?;
                let mut f = w.into_inner().map_err(|e| anyhow::anyhow!("{e}"))?;
                f.seek(SeekFrom::Start(0))?;
                f.write_all(&npy::header(self.opts_dtype, self.n_tokens))?;
                f.sync_all().ok();
            }
            Sink::Zst(e) => {
                e.finish()?; // BufWriter inside is flushed on drop
            }
        }
        let file_bytes = std::fs::metadata(&self.path)?.len();
        let sha256 = sha256_file(&self.path)?;
        let raw_sha256 = crate::hex(&self.raw_hash.finalize());
        Ok(Finished {
            n_tokens: self.n_tokens,
            sha256,
            raw_sha256,
            file_bytes,
        })
    }
}

// ---------------------------------------------------------------- reader

enum Src {
    Plain { f: File, data_off: u64 },
    Zst(Box<zeekstd::Decoder<'static, File>>),
}

/// Random-access token reader over a plain `.npy` or zstd-seekable shard.
pub struct ShardReader {
    src: Src,
    pub dtype: Dtype,
    pub n_tokens: u64,
}

impl ShardReader {
    /// `dtype_hint` is required for `.zst` shards (taken from the manifest); ignored for `.npy`.
    pub fn open(path: &Path, dtype_hint: Option<Dtype>) -> Result<Self> {
        let name = path.to_string_lossy();
        if name.ends_with(".zst") {
            let dtype = dtype_hint.context("dtype required for compressed shard")?;
            let f = File::open(path)?;
            let dec = zeekstd::Decoder::new(f)?;
            let total = dec.seek_table().size_decomp();
            if total % dtype.width() as u64 != 0 {
                bail!("compressed size {total} not a multiple of dtype width");
            }
            Ok(Self {
                n_tokens: total / dtype.width() as u64,
                dtype,
                src: Src::Zst(Box::new(dec)),
            })
        } else {
            let f = File::open(path)?;
            let mut h = [0u8; npy::HEADER_LEN];
            f.read_exact_at(&mut h, 0)?;
            let (dtype, n, off) = npy::parse_header(&h)?;
            Ok(Self {
                src: Src::Plain {
                    f,
                    data_off: off as u64,
                },
                dtype,
                n_tokens: n,
            })
        }
    }

    /// Read tokens [start, start+len).
    pub fn read_range(&mut self, start: u64, len: usize) -> Result<Vec<u32>> {
        if start + len as u64 > self.n_tokens {
            bail!("range {start}+{len} beyond shard length {}", self.n_tokens);
        }
        let w = self.dtype.width();
        let mut bytes = vec![0u8; len * w];
        if len > 0 {
            match &mut self.src {
                Src::Plain { f, data_off } => {
                    f.read_exact_at(&mut bytes, *data_off + start * w as u64)?
                }
                Src::Zst(d) => {
                    d.set_offset(start * w as u64)?;
                    d.set_offset_limit((start + len as u64) * w as u64)?;
                    d.read_exact(&mut bytes)?;
                }
            }
        }
        Ok(match self.dtype {
            Dtype::U16 => bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]) as u32)
                .collect(),
            Dtype::U32 => bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        })
    }
}
