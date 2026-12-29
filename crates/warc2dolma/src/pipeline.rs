//! Streaming file pipeline: reader thread -> bounded channel -> rayon extraction -> ordered zstd writer.
use crate::extract::{detect_lang, extract_text};
use anyhow::{Context, Result};
use fastwarc::warc::iter::ArchiveIterator;
use fastwarc::warc::record::WarcRecordType;
use rayon::prelude::*;
use serde::Serialize;
use serde_json::json;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::sync_channel;
use std::time::Instant;
use time::format_description::well_known::Rfc3339;

pub struct Config {
    pub min_chars: usize,
    pub max_html_bytes: u64,
    pub batch_records: usize,
    pub batch_bytes: usize,
    pub zstd_level: i32,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            min_chars: 20,
            max_html_bytes: 4 << 20,
            batch_records: 256,
            batch_bytes: 32 << 20,
            zstd_level: 3,
        }
    }
}

#[derive(Default, Serialize, Debug, Clone)]
pub struct Stats {
    pub warc_file: String,
    pub records_seen: u64,
    pub response_records: u64,
    pub http_non_200: u64,
    pub non_html: u64,
    pub html_200: u64,
    pub read_errors: u64,
    pub extracted: u64,
    pub empty: u64,
    pub warc_gz_bytes_in: u64,
    pub html_bytes_in: u64,
    pub text_bytes_out: u64,
    pub approx_words_out: u64,
    pub approx_tokens_out: u64,
    pub output_zst_bytes: u64,
    pub wall_secs: f64,
    pub mb_per_s_warc_gz: f64,
    pub mb_per_s_html: f64,
    pub docs_per_s: f64,
    pub per_lang: BTreeMap<String, u64>,
    pub per_encoding: BTreeMap<String, u64>,
    pub threads: usize,
}

struct Job {
    url: String,
    record_id: String,
    date: String,
    content_type: String,
    charset: Option<String>,
    html: Vec<u8>,
}

fn stem(p: &Path) -> String {
    let n = p.file_name().unwrap().to_string_lossy().to_string();
    for suf in [".warc.gz", ".warc.zst", ".warc"] {
        if let Some(s) = n.strip_suffix(suf) {
            return s.to_string();
        }
    }
    n
}

pub fn doc_id(record_id: &str) -> String {
    format!(
        "{:032x}",
        xxhash_rust::xxh3::xxh3_128(
            record_id
                .trim()
                .trim_matches(|c| c == '<' || c == '>')
                .as_bytes()
        )
    )
}

/// Build a Dolma document from one job; None if empty/short.
fn make_doc(j: &Job, cfg: &Config, warc_file: &str, added: &str) -> (Option<String>, String) {
    let ex = extract_text(&j.html, j.charset.as_deref());
    let enc = ex.encoding.to_string();
    if ex.text.chars().count() < cfg.min_chars {
        return (None, enc);
    }
    let (lang, score, rank) = detect_lang(&ex.text);
    let doc = json!({
        "id": doc_id(&j.record_id),
        "text": ex.text,
        "source": "cc",
        "added": added,
        "created": j.date,
        "metadata": {
            "url": j.url, "warc_url": j.url, "WARC-Target-URI": j.url, "warc_file": warc_file, "warc_record_id": j.record_id,
            "lang": lang, "lang_score": (score * 1000.0).round() / 1000.0, "lang_rank": rank,
            "content_type": j.content_type, "html_bytes": j.html.len(),
        }
    });
    (Some(doc.to_string()), enc)
}

pub fn process_file(input: &Path, out_dir: &Path, stats_dir: &Path, cfg: &Config) -> Result<Stats> {
    let t0 = Instant::now();
    let name = stem(input);
    let warc_file = input.file_name().unwrap().to_string_lossy().to_string();
    std::fs::create_dir_all(out_dir)?;
    std::fs::create_dir_all(stats_dir)?;
    let out_path = out_dir.join(format!("{name}.jsonl.zst"));
    let tmp_path = out_dir.join(format!("{name}.jsonl.zst.tmp"));
    let added = time::OffsetDateTime::now_utc().format(&Rfc3339)?;
    let mut st = Stats {
        warc_file: warc_file.clone(),
        threads: rayon::current_num_threads(),
        ..Default::default()
    };
    st.warc_gz_bytes_in = std::fs::metadata(input)?.len();

    let (tx, rx) = sync_channel::<Vec<Job>>(2);
    let in_path: PathBuf = input.to_path_buf();
    let (batch_records, batch_bytes, max_html) =
        (cfg.batch_records, cfg.batch_bytes, cfg.max_html_bytes);
    // Reader thread owns the (non-Send) WARC iterator; returns counters when done.
    let reader = std::thread::spawn(move || -> Result<(u64, u64, u64, u64, u64)> {
        let f = BufReader::with_capacity(
            1 << 20,
            File::open(&in_path).with_context(|| format!("open {in_path:?}"))?,
        );
        let it = ArchiveIterator::new(f);
        let (mut seen, mut resp, mut non200, mut nonhtml, mut errs) =
            (0u64, 0u64, 0u64, 0u64, 0u64);
        let (mut batch, mut bytes) = (Vec::<Job>::new(), 0usize);
        for rec in it {
            seen += 1;
            let rec = match rec {
                Ok(r) => r,
                Err(e) => {
                    // Truncated/corrupt tail (e.g. partial download): keep everything read so far.
                    errs += 1;
                    eprintln!(
                        "warn: {:?}: stream error after {} records ({}); stopping, keeping complete records",
                        in_path,
                        seen - 1,
                        e
                    );
                    break;
                }
            };
            let mut r = rec.borrow_mut();
            if r.record_type() != WarcRecordType::Response {
                continue;
            }
            resp += 1;
            if !r.is_http_parsed() || r.http_headers().and_then(|h| h.status_code()) != Some(200) {
                non200 += 1;
                continue;
            }
            let ct = r
                .http_content_type()
                .unwrap_or_default()
                .to_ascii_lowercase();
            if !(ct == "text/html" || ct == "application/xhtml+xml") {
                nonhtml += 1;
                continue;
            }
            let mut html = Vec::new();
            let ok = match r.reader_mut() {
                Some(rd) => rd.take(max_html).read_to_end(&mut html).is_ok(),
                None => false,
            };
            if !ok {
                errs += 1;
                continue;
            }
            let job = Job {
                url: r
                    .headers()
                    .get("WARC-Target-URI")
                    .map(|s| s.to_string())
                    .unwrap_or_default(),
                record_id: r.record_id().map(|s| s.to_string()).unwrap_or_default(),
                date: r
                    .headers()
                    .get("WARC-Date")
                    .map(|s| s.to_string())
                    .unwrap_or_default(),
                content_type: ct,
                charset: r.http_charset().map(|s| s.to_string()),
                html,
            };
            drop(r);
            bytes += job.html.len();
            batch.push(job);
            if batch.len() >= batch_records || bytes >= batch_bytes {
                if tx.send(std::mem::take(&mut batch)).is_err() {
                    break;
                }
                bytes = 0;
            }
        }
        if !batch.is_empty() {
            let _ = tx.send(batch);
        }
        Ok((seen, resp, non200, nonhtml, errs))
    });

    let file = File::create(&tmp_path)?;
    let mut enc = zstd::stream::Encoder::new(BufWriter::new(file), cfg.zstd_level)?;
    enc.multithread(2)?;
    for batch in rx {
        let results: Vec<(Option<String>, String, usize)> = batch
            .par_iter()
            .map(|j| {
                let (d, e) = make_doc(j, cfg, &warc_file, &added);
                (d, e, j.html.len())
            })
            .collect();
        for (doc, e, hb) in results {
            st.html_200 += 1;
            st.html_bytes_in += hb as u64;
            *st.per_encoding.entry(e).or_default() += 1;
            match doc {
                Some(line) => {
                    st.extracted += 1;
                    // pull lang/text length back out cheaply
                    let v: serde_json::Value = serde_json::from_str(&line)?;
                    let text = v["text"].as_str().unwrap_or("");
                    st.text_bytes_out += text.len() as u64;
                    st.approx_words_out += text.split_whitespace().count() as u64;
                    *st.per_lang
                        .entry(v["metadata"]["lang"].as_str().unwrap_or("und").to_string())
                        .or_default() += 1;
                    enc.write_all(line.as_bytes())?;
                    enc.write_all(b"\n")?;
                }
                None => st.empty += 1,
            }
        }
    }
    let mut w = enc.finish()?;
    w.flush()?;
    drop(w);
    let (seen, resp, non200, nonhtml, errs) = reader
        .join()
        .map_err(|_| anyhow::anyhow!("reader panicked"))??;
    st.records_seen = seen;
    st.response_records = resp;
    st.http_non_200 = non200;
    st.non_html = nonhtml;
    st.read_errors = errs;
    std::fs::rename(&tmp_path, &out_path)?;
    st.output_zst_bytes = std::fs::metadata(&out_path)?.len();
    st.wall_secs = t0.elapsed().as_secs_f64();
    st.mb_per_s_warc_gz = st.warc_gz_bytes_in as f64 / 1e6 / st.wall_secs;
    st.mb_per_s_html = st.html_bytes_in as f64 / 1e6 / st.wall_secs;
    st.docs_per_s = st.extracted as f64 / st.wall_secs;
    // ~4 bytes/token rule of thumb for mixed web text
    st.approx_tokens_out = st.text_bytes_out / 4;
    std::fs::write(
        stats_dir.join(format!("warc2dolma_{name}.json")),
        serde_json::to_string_pretty(&st)?,
    )?;
    Ok(st)
}
