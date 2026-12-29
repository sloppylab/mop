//! Dolma documents reader (`.jsonl`, `.jsonl.zst`).
use anyhow::{Context, Result};
use serde::Deserialize;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
pub struct Doc {
    pub id: String,
    pub text: String,
    #[serde(default)]
    pub source: Option<String>,
}

/// Expand files/dirs into a sorted list of document files (dirs: recursive, `*.jsonl`, `*.jsonl.zst`).
pub fn expand_inputs(inputs: &[PathBuf]) -> Result<Vec<PathBuf>> {
    fn walk(p: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
        if p.is_dir() {
            let mut ents: Vec<_> = std::fs::read_dir(p)?.collect::<std::io::Result<Vec<_>>>()?;
            ents.sort_by_key(|e| e.file_name());
            for e in ents {
                walk(&e.path(), out)?;
            }
        } else {
            let n = p.to_string_lossy();
            if n.ends_with(".jsonl.zst") || n.ends_with(".jsonl") {
                out.push(p.to_path_buf());
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    for i in inputs {
        if i.is_file() {
            out.push(i.clone());
        } else if i.is_dir() {
            walk(i, &mut out)?;
        } else {
            anyhow::bail!("input not found: {}", i.display());
        }
    }
    Ok(out)
}

pub fn open_lines(path: &Path) -> Result<Box<dyn BufRead + Send>> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    if path.to_string_lossy().ends_with(".zst") {
        Ok(Box::new(BufReader::with_capacity(
            1 << 20,
            zstd::Decoder::new(f)?,
        )))
    } else {
        Ok(Box::new(BufReader::with_capacity(1 << 20, f)))
    }
}

/// Call `f` for every doc in order; stop early if `f` returns Ok(false).
pub fn for_each_doc(path: &Path, mut f: impl FnMut(Doc) -> Result<bool>) -> Result<()> {
    let mut r = open_lines(path)?;
    let mut line = String::new();
    let mut ln = 0usize;
    loop {
        line.clear();
        if r.read_line(&mut line)? == 0 {
            return Ok(());
        }
        ln += 1;
        if line.trim().is_empty() {
            continue;
        }
        let d: Doc = serde_json::from_str(&line)
            .with_context(|| format!("{}:{ln}: bad Dolma JSON line", path.display()))?;
        if !f(d)? {
            return Ok(());
        }
    }
}
