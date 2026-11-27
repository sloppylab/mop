# embtag

Glue crate: Dolma `documents/*.jsonl.zst` -> multilingual-e5-small (int8 ONNX, via `ort`) embeddings -> the three linear heads
trained in `classifiers/v2` -> Dolma attribute files `attributes/embtag/<file>.jsonl.zst`. CPU only. Rust binary `embtag`.
Part of `conveyor/` (see `classifiers/v2/MODELS_V2.md`, "Embedding model"). Reused: `ort` (ONNX Runtime 1.31), `tokenizers`, `npyz`, `rayon`, `zstd`. Own code: ~300 lines of glue.

## Build / test
```
export CARGO_TARGET_DIR=/some/dir
cargo build --release                  # binary: $CARGO_TARGET_DIR/release/embtag (34 MB, ONNX Runtime linked statically)
cargo build --release --features coreml  # adds `--coreml` (see Numbers: it is slower)
cargo test --release                   # 4 tests: prep, pooling+L2, npz head load, end-to-end on 5 docs (+ determinism across workers)
```
First build downloads the ONNX Runtime static lib from cdn.pyke.io (9.7 MB archive, 83 MB unpacked in `~/Library/Caches/ort.pyke.io`).
`build.rs` links clang's `libclang_rt.osx` (that lib needs `___isPlatformVersionAtLeast`; found via `cc --print-resource-dir`, needs Xcode CLT).
No model download: uses `classifiers/v2/emb/e5s/{onnx/model_int8.onnx,tokenizer.json}` and `classifiers/v2/models/emb_head_{edu6,llm,boil}.npz`.

## Command
```
embtag DIR_OR_FILES... --out OUT
      [--model-dir classifiers/v2/emb/e5s] [--heads-dir classifiers/v2/models]
      [--prefix "query: "] [--max-len 512] [--max-chars 5000] [--batch 16] [--chunk 1024]
      [--workers 1] [--intra-threads 10] [--max-docs N] [--coreml]
```
Inputs: files or directories (recursive, sorted) of `*.jsonl.zst` / `*.jsonl`, each line `{id, text, ...}`.
Output per input file: `OUT/attributes/embtag/<basename>.jsonl.zst`, same row order as the input, one line per doc:
```
{"id":"...","attributes":{"e5_edu":0.78,"e5_llm_likely":2.51,"e5_boilerplate":-2.01}}
```
Values are **raw head outputs, not probabilities**: `e5_edu` = ridge prediction of the 0-5 edu score (w.x+b); `e5_llm_likely`, `e5_boilerplate` = logistic **logits** (sklearn `decision_function`; probability = sigmoid). Thresholds from `MODELS_V2.md` / `work/emb_results.json` are on this scale. Not span attributes (no `[start,end,score]`), just one number per doc, joinable by `id`. A summary JSON (docs, tokens, wall, docs/s, tok/s) goes to stdout.

## Pipeline (exact copy of `classifiers/v2/embed.py` + `common.prep`)
text -> `\n` -> space, first 5000 chars -> `"query: "` + text -> HF tokenizer.json (special tokens on, truncation 512, pad id 1 to batch max) -> ONNX `input_ids, attention_mask, token_type_ids(=0)` -> mean pooling over valid tokens -> L2 norm -> `w.x+b` per head (f64 accumulation).
Docs are read in chunks of `--chunk`, sorted by token length (stable, ties by input index) and cut into batches of `--batch`; `--workers` ONNX sessions (each `--intra-threads` threads) run batches in parallel; results are put back in input order.
**Determinism**: batch composition depends only on `--batch`/`--chunk` and the data, so output is byte-identical for any `--workers`/`--intra-threads` (tested 1x10, 2x5, 5x2, 10x1 on 1000 docs: `cmp` equal).
**Batch caveat (property of the model, not of embtag)**: dynamic int8 quantisation computes activation scales over the whole padded batch, so a doc's score depends slightly on its batch mates. In Python, batch 16 vs batch 1 on the same 200 docs differ by up to 0.05 (edu) / 0.2 (llm, boil) in score. Keep `--batch`/`--chunk` fixed across runs if you need reproducible scores; `--batch 1` is padding-free (slower).

## Numbers (Apple M5 10 cores, shared machine, load avg 4-11 during runs, so lower bounds; release build)
Parity vs Python (`scripts/py_ref.py` imports the real `classifiers/v2/embed.py`; `scripts/compare.py` diffs; run with `.venv/bin/python -I`):
| set | python batching | max abs diff e5_edu / e5_llm / e5_boil |
|---|---|---|
| 200 docs | stable length sort (same batches as embtag) | 7.6e-7 / 2.8e-6 / 2.5e-6 |
| 1000 docs | same | 1.2e-6 / 4.1e-6 / 4.2e-6 |
| 200 docs, batch 1 both sides (no padding) | n/a | 1.1e-6 / 2.7e-6 / 4.1e-6 |
| 200 docs | unmodified `embed.py` (np.argsort, unstable tie order => other batches) | 0.046 / 0.196 / 0.157 (the batch effect above, not an embtag error) |
1000 docs (mean 3.5k chars, 352k tokens incl. specials, multilingual, from `classifiers/v2/data/docs.jsonl`), 16 docs/batch:
| run | docs/s | tokens/s |
|---|---|---|
| Python onnxruntime 1.32, 10 threads (`embed.embed`) | 35.0 | 12.3k |
| embtag 1 worker x 10 intra threads | 36.7-40.5 | 12.9-14.3k |
| embtag 2 x 5 | 40.2 | 14.1k |
| embtag 5 x 2 | 43.1 | 15.2k |
| embtag 10 x 1 | **46.2** | **16.3k** |
Rust tokenization is 0.27 s of ~25 s (1%); the rest is ONNX. Best layout is many single-thread sessions (ORT intra-op scaling is poor: 1 thread 6.2k tok/s in Python, 10 threads 12k). Cost: ~120 MB RSS per session. CoreML EP (`--features coreml --coreml`): 2.2 docs/s (dynamic shapes, partitions fall back), so not worth it; flag is trivial though.

## Problems met
- `ort` 2.0.0-rc.15 with its default `api-31` feature installs an automatic EP selection policy that picks CoreML: **5x slower (6 docs/s) and numerically different (0.3-1.4 logit)**. Fixed by `default-features=false` + `api-21` (see Cargo.toml). Do not re-enable default features.
- Only one `ort` Environment per process (tests share one via `OnceLock`).
- Decided against `candle`: not needed, `ort` static lib is 9.7 MB download.
