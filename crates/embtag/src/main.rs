use anyhow::Result;
use clap::Parser;
use embtag::*;
use std::path::PathBuf;

/// Dolma documents/*.jsonl.zst -> attributes/embtag/<file>.jsonl.zst with e5_edu, e5_llm_likely, e5_boilerplate.
#[derive(Parser)]
#[command(version)]
struct Args {
    /// files or directories (recursive) of *.jsonl.zst / *.jsonl with {id,text}
    inputs: Vec<PathBuf>,
    /// output root; files go to OUT/attributes/embtag/<basename>
    #[arg(long)]
    out: PathBuf,
    /// directory with model_int8.onnx's parent: e5s dir containing onnx/model_int8.onnx and tokenizer.json
    #[arg(long, default_value = "classifiers/v2/emb/e5s")]
    model_dir: PathBuf,
    /// directory with emb_head_{edu6,llm,boil}.npz
    #[arg(long, default_value = "classifiers/v2/models")]
    heads_dir: PathBuf,
    #[arg(long, default_value = "query: ")]
    prefix: String,
    #[arg(long, default_value_t = 512)]
    max_len: usize,
    #[arg(long, default_value_t = 5000)]
    max_chars: usize,
    #[arg(long, default_value_t = 16)]
    batch: usize,
    /// docs read, length-sorted and batched together (output order is unaffected)
    #[arg(long, default_value_t = 1024)]
    chunk: usize,
    /// number of ONNX sessions / rayon threads running batches in parallel
    #[arg(long, default_value_t = 1)]
    workers: usize,
    /// ONNX Runtime intra-op threads per session
    #[arg(long, default_value_t = 10)]
    intra_threads: usize,
    #[arg(long)]
    max_docs: Option<usize>,
    /// use the CoreML execution provider (needs `--features coreml`)
    #[arg(long)]
    coreml: bool,
}

fn main() -> Result<()> {
    let a = Args::parse();
    let cfg = Config {
        model: a.model_dir.join("onnx/model_int8.onnx"),
        tokenizer: a.model_dir.join("tokenizer.json"),
        heads_dir: a.heads_dir.clone(),
        prefix: a.prefix,
        max_len: a.max_len,
        max_chars: a.max_chars,
        batch: a.batch,
        chunk: a.chunk,
        workers: a.workers,
        intra_threads: a.intra_threads,
        coreml: a.coreml,
    };
    let heads = Heads::load(&cfg.heads_dir)?;
    let emb = Embedder::new(&cfg)?;
    let files = collect_inputs(&a.inputs)?;
    let t0 = std::time::Instant::now();
    let mut st = Stats::default();
    for f in &files {
        let o = a.out.join("attributes/embtag").join(
            f.file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .trim_end_matches(".jsonl.zst")
                .trim_end_matches(".jsonl")
                .to_string()
                + ".jsonl.zst",
        );
        let n = tag_file(&emb, &heads, f, &o, a.max_docs, &mut st)?;
        eprintln!("{} -> {} ({n} docs)", f.display(), o.display());
    }
    let wall = t0.elapsed().as_secs_f64();
    println!(
        "{}",
        serde_json::json!({"files": files.len(), "docs": st.docs, "tokens": st.tokens, "wall_s": wall, "tokenize_s": st.tokenize_s, "infer_s": st.infer_s,
        "docs_per_s": st.docs as f64 / wall, "tok_per_s": st.tokens as f64 / wall, "workers": a.workers, "intra_threads": a.intra_threads, "batch": a.batch})
    );
    Ok(())
}
