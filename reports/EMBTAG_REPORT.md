# embtag report, 2026-11-27
Crate `crates/embtag` (README there has commands, format, numbers). Rust port of the e5-small embedding tagger.
- **Runtime**: `ort` 2.0.0-rc.15 (ONNX Runtime 1.31, prebuilt static lib, 9.7 MB download; binary 34 MB). No candle needed. Reused: ort, tokenizers 0.23, npyz, rayon, zstd.
- **Parity**: vs the Python pipeline (real `embed.py`, heads from the same npz) max abs score diff 1.2e-6 (edu), 4.1e-6 (llm), 4.2e-6 (boil) on 1000 docs, when batches are identical. Against the unmodified `embed.py` (unstable argsort => different batch mates) up to 0.05 / 0.2 / 0.16: the int8 model itself changes by that much with batch composition (Python batch 16 vs batch 1 shows the same spread). 1e-3 holds only with identical batching; with `--batch 1` it holds against Python batch 1 (4e-6).
- **Speed** (1000 docs, 352k tokens, loaded machine): Python 35 docs/s, 12.3k tok/s; embtag 10 sessions x 1 thread 46 docs/s, 16.3k tok/s (+32%); 1x10 threads 37-40 docs/s. CoreML EP: 2.2 docs/s.
- **Output**: raw ridge score / logits (not probabilities) in `attributes/embtag/<file>.jsonl.zst`, byte-identical for any worker/thread layout.
- **Problems**: (1) ort default features (`api-31`) auto-select CoreML => 5x slower and different numbers; fixed with `api-21`. (2) link needed clang_rt (`build.rs`). (3) batch-dependence of the dynamic-int8 model (above); keep batch/chunk fixed in production. (4) CoreML feature builds but is slow.
- Tests: `cargo test --release` 4/4 pass (prep, pooling+L2, npz head, end-to-end 5 docs + worker determinism).
