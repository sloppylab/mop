use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;
use warc2dolma::pipeline::{Config, process_file};

/// Convert Common Crawl WARC files to Dolma documents (documents/<name>.jsonl.zst + stats JSON).
#[derive(Parser)]
struct Args {
    /// Input .warc.gz files
    #[arg(required = true)]
    inputs: Vec<PathBuf>,
    /// Output directory for documents/*.jsonl.zst
    #[arg(short, long)]
    out: PathBuf,
    /// Directory for per-file stats JSON
    #[arg(short, long)]
    stats: PathBuf,
    /// Rayon threads (default: all cores)
    #[arg(short = 'j', long)]
    threads: Option<usize>,
    /// Drop extracted texts shorter than this many chars
    #[arg(long, default_value_t = 20)]
    min_chars: usize,
}

fn main() -> Result<()> {
    let a = Args::parse();
    if let Some(n) = a.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global()?;
    }
    let cfg = Config {
        min_chars: a.min_chars,
        ..Default::default()
    };
    for p in &a.inputs {
        let s = process_file(p, &a.out, &a.stats, &cfg)?;
        eprintln!(
            "{}: seen={} html200={} extracted={} empty={} {:.1}s {:.1} MB/s(gz) {:.0} docs/s",
            s.warc_file,
            s.records_seen,
            s.html_200,
            s.extracted,
            s.empty,
            s.wall_secs,
            s.mb_per_s_warc_gz,
            s.docs_per_s
        );
    }
    Ok(())
}
