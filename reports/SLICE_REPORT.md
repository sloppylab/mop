# Slice run report — 2026-11-27

Input: one truncated Common Crawl WARC piece, CC-MAIN-2026-47 `...00004.warc.gz`, 591 MB (the hostel network was too slow for more).
Everything ran on the MacBook (Apple M5, 10 cores), CPU only. Script: `run_slice.sh`.

## Funnel
| Stage | Tool | Docs out | Time |
|---|---|---|---|
| WARC records | fastwarc | 45,114 records, 14,781 HTML 200 | |
| 0 extract | warc2dolma (resiliparse) | 13,353 (49.9 MB text) | 4.2 s |
| 1 heuristics | datamap-rs, Ai2 dclm config | 2,655. Removed: 8,693 not English (config is en-only), 796 too short, 783 repetition, 203 line-removal ratio, 60 URL banlist | 6.1 s |
| 2 exact dedup | duplodocus | 20 extra copies | <1 s |
| 3 MinHash dedup | duplodocus 20×5 bands | 28 near-dups | 1 s |
| 4 fastText tags | datamap-rs + our models | tags only | 1.3 s |
| 5 decontamination | bff vs 106 benchmarks / 56M 13-grams | 3 docs: **all false positives** (boilerplate inside agentic-benchmark traces) | 1.2 s |
| 6 selection | scripts/select.py | **2,604 docs = 2.39M DeepSeek-V3 tokens** | <1 s |
| 7 shards | tokshard (zstd-seekable) | verify OK, 200/200 round-trip | 0.5 s |
| 8 LLM labels | OpenCode Go, deepseek-v4.1-flash | 2,655 labelled, 0 failures, $0.49 list | 55 min (rate limit ~0.8 doc/s) |

Yield is 0.4% of WARC bytes → clean English tokens. Real web text runs 4.76 bytes/token, and token ids compress 2.35× with 65k-token frames.

## Findings
1. **The pipeline works end to end using reused tools.** Our own code is warc2dolma, tokshard, select.py and the configs. CPU throughput is ~3k docs/s through extraction and filters, which is far above what the network can feed.
2. **LLM-generated web text is the dominant quality problem in 2026 crawls.** The LLM labeller rates 38% of filtered English pages as LLM-likely 4–5 out of 5. Among pages it scores edu ≥3 (156, i.e. 5.9%), **40% look AI-generated** (63) and only 61 look human. FineWeb-Edu-style "educational" filtering on fresh crawls therefore selects AI filler. Our fastText edu score even rises with LLM-likelihood. This confirms DeepSeek-V4.1's "implicit duplication" hint, and it is our main opportunity versus Dolma 3 / SmolLM3, whose classifiers were built on older crawls.
3. **Our fastText classifiers are not usable as gates.** edu has binary F1 0.57. aigen correlates 0.05 with the LLM labels and flags 25% of 2019 human text. Next: train them on Go labels.
4. **Decontamination needs a cleaner reference.** Registry-derived agentic benchmarks carry web boilerplate (affiliate disclaimers, the Anubis bot-wall), which causes false positives. Fix: drop reference 13-grams that also occur frequently in web text, or restrict to Q/A fields.
5. Bot-challenge pages ("Anubis", JShelter) survive the dclm heuristics. Add a substring banlist.
6. Intra-file dedup is small (~2%). The real dedup signal needs many files and crawls.

## Next (in order)
1. Label ~20–50k docs with Go (≈ $4–10, a few 5h windows; ~0.8 doc/s, so leave it running overnight on AC power). Source docs: more WARC pieces once a fast link is available. Until then, the 13k multilingual docs already extracted.
2. Train v2 classifiers on Go labels: fastText plus a small embedding model (candle/ort) for edu and for llm-likelihood. Audit 300 docs with kimi-k3.
3. Clean the decon reference (finding 4) and add the bot-wall banlist (finding 5).
4. On a fast network or ryzen (owner's go): download ~100 WARC pieces (~100 GB) → ~250M tokens to test cross-file dedup and the classifier gates at scale. Then the DataDecide 60M trainer check (DS_SCALE_PLAN §6–7).

## Update — v2 classifiers and decon v2 (2026-11-27)
- **Classifiers v2** (`classifiers/v2/MODELS_V2.md`): trained on 3,975 Go labels (English + partial multilingual), split by domain.

  | Target | v1 | v2 fastText (.ftz, 3.8 MB) | v2 multilingual-e5-small + linear head |
  |---|---|---|---|
  | llm_likely AUROC | 0.51 | 0.89 | **0.92** (precision 0.955 at recall 0.5) |
  | boilerplate AUROC | — | 0.89 | **0.94** |
  | edu Spearman | 0.60 (FineWeb-Edu labels) | 0.51 | **0.64** (edu ≥3 AUROC 0.87, only 39 test positives, so no claimed win) |

  e5 runs at 24–45 docs/s on CPU, ~100× slower than fastText. Use it as a second-stage tagger after the cheap filters.
  Learning curve: fastText still climbs with more labels, while e5 flattens. Next, finish the 13k labels, retrain, then decide on 50k.
- **Decon v2**: 0 false positives on the slice (v1: 5), 20/20 planted items caught. Items flattened to a single line are caught 11/20.
- **Bot-wall banlist** (`configs/dclm_plus.yaml`): 9 extra junk pages removed, all verified. Some entries were tuned on this slice.
- `run_slice.sh` now uses dclm_plus + decon_v2.
- **Label audit** (kimi-k3 vs deepseek-v4.1-flash, 300 English docs, $1.39): edu Spearman 0.75 (±1: 99%), LLM-likelihood 0.87 (the ≥4 call agrees 89%), info density 0.83, boilerplate 86% agreement. The cheap labeller is trustworthy enough for bulk labels.
- **embtag** (Rust, `ort` + `tokenizers`, `bin/embtag`): matches Python within 4e-6 at identical batching, 46 docs/s with 10×1-thread sessions (Python: 35). Int8 dynamic quantization makes scores depend on batch-mates (up to 0.2 logit), so keep `--batch/--chunk` fixed in production. CoreML is slower (2.2 docs/s). Report: `reports/EMBTAG_REPORT.md`.
