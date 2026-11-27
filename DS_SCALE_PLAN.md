# DS_SCALE_PLAN — what it takes to train a DeepSeek-V4.1-Flash-class model, and what we build instead

Written 2026-11-26. Sources read: DeepSeek-V4.1-Flash report (arXiv 2609.19969, 17 Sep 2026, §1–5 verbatim),
DeepSeek-V4 report (arXiv 2606.19348, abstract/intro verbatim, rest via summary), HF card deepseek-ai/DeepSeek-V4.1-Flash.
Registry: model id 1 (`deepseek-v4.1-flash`) has the full config in `model_params`.

## 0. Decision (TL;DR)
1. **A V4.1-Flash replica cannot be trained.** The final run alone is about 3.5M H800-hours (~$7M at $2/GPU-h). Ablations and data work cost several times more. On one 4090 it would take about 2,000 years, and the weights don't fit anyway.
2. **The data side is where DeepSeek is weakest (it publishes almost nothing), and that part we can build.** Design a pipeline that could run at full scale ("world-level conveyor"). Run it on a slice: 1 Common Crawl snapshot plus the code and math sources, about 0.3–1T tokens.
3. **Goal (owner decision 2026-11-26): beat OLMo 3 (Dolma 3) and SmolLM3 data at equal proxy budget, fully open.** DeepSeek stays as architecture inspiration only, because its data recipe is closed and so not comparable. The arena is §6: DataDecide-style proxies (Ai2, arXiv 2504.11393), where 150M-scale rankings pick the 1B winner about 80% of the time.
4. **Rust: yes for the data tools** (CPU-bound, embarrassingly parallel). **No for training**: that is PyTorch plus CUDA/Triton kernels, and Rust gains nothing there.
5. **Storage**: 45T tokens is ~160–180 TB, not 10 TB. Streaming compressed shards is standard and IO is not the bottleneck (§3).
6. **Skip multimodal** for the curiosity build: image storage is PB-scale and needs CSAM hash filtering infra. Text plus code only.

## 1. What the paper actually says (V4.1-Flash)
| Item | Value | Status |
|---|---|---|
| Tokens | 45T, "multimodal", text-only : multimodal = 7:1 (~39.4T text) | verbatim |
| V4-Flash (predecessor) | 32T tokens (V4-Pro 33T) | verbatim (V4 report) |
| Seq length | sparse attention from token 0 at 64K, no dense warmup; 1M extension at 34T | verbatim |
| LR | warmup 2000 steps → 2.6e-4 const to 28T → cosine to 2.6e-5 by 40T → const to 45T | verbatim |
| Batch | 100.6M tokens, fixed | verbatim |
| Optimizer | Muon (linears, momentum 0.95, wd 0.1, update RMS 0.18, head-wise for Q/K); AdamW for norms; Sinkhorn-balanced momentum for embeddings/head; Engram LR ×5 | verbatim |
| MoE | 384 routed + 1 shared, 6 active, expert dim 2304; aux-free bias balance (0.001) + seq loss 1e-4 | verbatim |
| Size | 552B backbone + 196B Engram (n-gram hash memory, 2 modules at layers 1 and 14, n=2..4, 8 hash heads, ~16M rows/head, FP8, prefetched from host RAM) | verbatim |
| Layout | 40 layers = 20 "encoder" + 20 "decoder"; decoder global KV projected from the final encoder state, so prefill runs only the encoder (8B active) while decode uses 16B | verbatim |
| KV | CSA2 with cross-layer reuse, 890 B/token (~1/4 of V4-Flash) | verbatim |
| MTP | **not** used in pre-training. DSpark draft (3 blocks) is trained afterwards on the frozen backbone | verbatim |
| Data mix %, sources, dedup, classifiers, decontam, GPU count/hours, cost | **NOT STATED** | — |
| Data hints | filter "model-generated content with limited information gain" (weak-model outputs, bad MT) = "implicit duplication"; more recent code (repos, commits, libraries); webpages + PDFs; multimodal re-bootstrapped from Common Crawl; minimal synthetic for multimodal; overlapping text/multimodal docs → keep the multimodal version with the larger epoch count; best-fit packing, padding ≤1e-4 | verbatim |
| Base results vs V4-Flash-Base | MMLU-Pro 74.1/68.3, HumanEval 79.4/69.5, SimpleQA-V 42.3/30.1, GSM8K 93.0/90.8 | verbatim |

So DeepSeek gives the **architecture and schedule** but no real **data recipe**. The open-data literature (FineWeb/FineWeb-Edu/FineWeb-2, DCLM, Nemotron-CC, Dolma 3/OLMo 3, The Stack v2, MegaMath/FineMath, olmOCR, Common Pile) is where the know-how is.

## 2. Compute reality
- Train FLOPs ≈ 6 × 16.1e9 active × 45e12 = **4.3e24**. Attention, the vision tower and Engram are extra but smaller.
- Calibration: DeepSeek-V3 used 2.664M H800-h for 3.3e24 FLOPs, about 340 effective TFLOPS/GPU. At that rate V4.1-Flash is **~3.5M H800-h**: ~2,000 H800 for ~75 days, or **~$7M** at DeepSeek's own $2/h convention. That covers the final run only.
- One RTX 4090 at ~66 effective TFLOPS bf16: 4.3e24 / 6.6e13 s ≈ **2,000 years**. Holding the weights needs ~760 GB in FP8 before optimizer state.
- What the 4090 can do: a 1B proxy on 20–30B tokens in ~2–4 days. That is the DCLM "1B-1x" scale, where data-quality differences are already measurable.

## 3. Storage and streaming (correcting "45T ≈ 10 TB")
- The DeepSeek tokenizer averages ~4 bytes of UTF-8 per token across EN/ZH/code. 39.4T text tokens ≈ **~160 TB raw text**, counted with repetition.
- 45T counts **epochs**: high-quality sources are repeated (the paper mentions epoch counts). Unique text is probably around 15–30T tokens, i.e. 60–120 TB raw and **~20–35 TB zstd** (text compresses ~3.5×). That is an inference; DeepSeek doesn't state unique tokens.
- Token ids: vocab 129,280 needs 17 bits, so uint32 (4 B/token) or packed 17-bit. Pre-tokenized unique data ≈ 60–120 TB; zstd on ids gives only ~1.5–2×.
- **Streaming compressed is fine and standard.** At 45T tokens over ~75 days the cluster eats ~7M tokens/s ≈ 28 MB/s of ids. One zstd core decompresses >500 MB/s. IO is a non-issue; determinism and resumability are the real concerns.
- Recommended format: shards of ~1–4 GB, zstd **seekable** frames, a per-shard index (doc offsets, token counts, source, quality bucket, dedup cluster id), and a manifest. Mixture weights are applied **at load time** by sampling shards per source, so changing the mix never re-writes data. The loader is deterministic from (seed, step) so restarts are exact.
- Option: store compressed **text** and tokenize on the fly in a Rust loader (HF `tokenizers` runs at several M tokens/s across a few cores). This keeps one copy across tokenizer experiments, which is good for us.
- Our slice: 1 CC snapshot WET ≈ ~10 TB compressed download (~1–2 days at 1 Gbps). After filtering that is ~100–300B tokens, ~1 TB zstd text. Fits on one disk.

## 4. The conveyor (world-level design, run at slice scale)
Every stage writes a manifest row per document: `doc_id, source, url, lang, stage verdicts, scores, cluster ids`. Nothing is deleted, only tagged. This makes ablation "rerun the mix with threshold X" free, and it makes the dataset auditable (our true-OSS bar).

**A. Acquisition**
- Web: Common Crawl, all snapshots 2013→2026. Use WARC, not WET, for real extraction; WET is acceptable for the slice. Also CC PDFs.
- Code: GitHub/Software Heritage (The Stack v2 approach), including commits/diffs, issues/PRs, notebooks, and recent repos (DeepSeek explicitly added recent code).
- Math/science: arXiv LaTeX source, peS2o, OpenWebMath/FineMath/MegaMath-style CC math extraction.
- Books/long documents: public-domain (Gutenberg, Common Pile), Wikipedia/wiki dumps, StackExchange, patents, legal/government.
- Multilingual: FineWeb-2 recipe (1000+ languages), GlotLID.

**B. Extraction**
- HTML → text with resiliparse/trafilatura, keeping math (MathML/LaTeX) and code blocks. Boilerplate removal.
- PDFs → VLM OCR (olmOCR-style). This is DeepSeek's "webpages and PDFs" long-doc source and the biggest untapped pool.

**C. Language ID + heuristics**
- fastText LID/GlotLID per document and per paragraph for mixed pages.
- Gopher + C4 + FineWeb rules: repetition n-gram fractions, symbol/word ratios, line punctuation, length.
- URL/domain blocklists and adult filters.

**D. Dedup (in this order)**
1. Exact: URL canonicalisation, then doc SHA-256.
2. Fuzzy MinHash-LSH on 5-gram shingles, ~14 bands × 8 rows (Jaccard ~0.8). Lesson from FineWeb: dedup *within* each crawl beats global dedup for quality. Lesson from Nemotron-CC: global dedup is needed for long horizons. **Decision:** global dedup on clusters, then keep the best-scoring member, and let the mixture re-upsample good clusters explicitly (DeepSeek's "epoch count" idea).
3. Line/paragraph dedup (CCNet-style) for template boilerplate.
4. Optional exact-substring (suffix-array) dedup for long repeated spans.
5. Semantic dedup (embedding + k-means, SemDeDup) for code and synthetic data.
6. **"Implicit duplication" filter (DeepSeek's one real data hint):** a classifier for LLM-generated / weak-model / machine-translated text. Train it on known-synthetic versus pre-2022 human text. It matters more every year as CC fills with LLM output.

**E. Quality**
- LLM-annotated scores (FineWeb-Edu style: a teacher such as Qwen3.8 rates ~500k docs on several *dimensions*: educational, reasoning density, factuality, code quality).
- Distill the scores into fast classifiers (fastText + small embedding model), DCLM fastText as a second opinion, then an ensemble into ~20 quality buckets (Nemotron-CC).
- Topic and format domains via a WebOrganizer-style taxonomy.
- **Do not drop mid/low buckets.** At long horizons unique tokens run out, so rewrite them instead (step F).

**F. Synthetic / rewriting** (where open recipes currently beat closed ones)
- Rephrase low/mid-quality web into QA, knowledge lists, distilled summaries and Wikipedia style (Nemotron-CC, WRAP).
- Math/code: synthetic problems, but only with **verification** (execution or answer check).
- Guard against collapse: diversity metrics, cap on the synthetic share, and run the implicit-duplication filter on our own synthetic data too.

**G. Code-specific**
- License detection (ScanCode). Drop autogenerated, minified, vendored and data files.
- Near-dup at file level. Repo-level packing in dependency order.
- FIM (DeepSeek keeps FIM from V3).
- A commit/diff → "edit" format.
- SWE-style trajectories only in mid-train.

**H. Decontamination**
- 13-gram overlap against every eval in `benchmarks`/`benchmark_specs` (registry). Also embedding-nearest-neighbour checks for paraphrases.
- Log what was removed per benchmark. The registry already has 10.7k benchmark entries to drive this.

**I. PII / safety**
- Regex and NER PII redaction (emails, phones, IPs, keys/secrets in code), toxicity tagging (tag, don't drop blindly).
- If images are ever added, CSAM hash matching is mandatory (LAION-5B lesson).

**J. Mixture + curriculum**
- Mixture search on proxies: RegMix/DataDecide-style, many 60M–150M runs that predict the 1B result.
- Stages:
  - Stable phase: broad, deduped, rewritten data.
  - Decay phase: DeepSeek decays 28T→40T. We use a WSD-style anneal on top buckets, math, code and long docs.
  - Long-context: DeepSeek extends at 34T, i.e. the last ~25%.
- **K. Tokenize + shard** as in §3.

## 5. Tooling — reuse ready Rust modules, write only glue (checked 2026-11-26 via GitHub API)
**Rule: we write no stage that a maintained OSS Rust tool already does.** Our own code is (a) YAML configs, (b) a thin Rust driver that chains the tools, (c) the two classifiers (trained models, not code), (d) a small tokenized-shard writer.

**Interchange format = Dolma format**: `documents/*.jsonl.zst` (id, text, source, metadata) plus parallel `attributes/<tagger>/*.jsonl.zst` (id → spans/scores). datamap-rs, duplodocus, bff and dolma all read JSONL(.zst). This *is* our manifest (§4): tag, never delete, select at mix time. Replaces the custom manifest idea.

| Stage | Reuse (repo, license, last push) | What it gives us | Gap → our glue |
|---|---|---|---|
| WARC read | **fastwarc** (chatnoir-eu/chatnoir-resiliparse, Apache-2.0, 2026-11-23; crate `fastwarc = "2"`) | gzip/zstd/lz4 WARC 1.0/1.1, very fast | none |
| HTML→text, encoding, boilerplate, lang-detect | **resiliparse** crate v2 (same repo, now Rust) | main-content extraction, encoding detection, fast LID | math/LaTeX preservation: test on math pages; fallback `dom_smoothie` (niklak, MIT, 2026-11-21, Readability port) |
| LID (long-tail) | `fasttext` crate (binds C++ fastText) + GlotLID v3 model / lid.176 | 2,000+ languages | the crate's maintenance is thin, but datamap-rs depends on `fasttext = "0.7"`, so take it via datamap |
| Heuristic filters + fastText scoring + annotate/partition/shuffle/reshard | **datamap-rs** (allenai, Apache-2.0, 2026-03-25) | Gopher repetition, C4/FineWeb-style line rules, MADLAD-400 sentence rules, URL banlists, fastText annotators, range/discrete partition (= quality buckets), reshard ~256 MB, shuffle. **Ships configs `dclm/`, `all_dressed/`, `code/`** (Ai2's OLMo 3 recipes) | only config tuning |
| Exact + fuzzy dedup | **duplodocus** (allenai, Apache-2.0, 2026-11-07) | exact (128-bit hash) and MinHash-LSH, in-memory or disk-based/distributed, annotate-or-remove | none. Library alternative: `gaoya` (MIT, MinHash/SimHash index) |
| Bloom dedup, paragraph dedup, **decontamination** | **bff** (allenai, Apache-2.0, 2024; fork revbucket/bff more active) or dolma `dedupe` (Rust core) | preload a filter from all eval sets, run read-only → contamination tags | script: export registry benchmarks → JSONL |
| Exact substring (suffix array) | google-research/deduplicate-text-datasets (Apache-2.0, **archived** but works) | ExactSubstr from Lee et al. 2021 | optional, slice-only (needs ~4–5× input size of disk) |
| Semantic dedup / embeddings | **candle** (HF, Apache-2.0) or **ort** (ONNX Runtime bindings, Apache-2.0) on the 4090 + **lance** (Apache-2.0) vector index | Rust-native embedding inference + ANN | k-means/cluster pick: ~200 lines |
| Quality + "implicit-duplication" classifiers | train with fastText CLI (Qwen3.8 labels) → plug into datamap `fasttext_annotator`; bigger encoder via candle | — | **our real contribution**: labels + model files |
| Code licenses | askalono (Apache-2.0, archived 2024, SPDX matching; still usable) | per-file/repo license detection | none |
| Manifest analytics / mix selection | **polars** / arrow-rs / DataFusion | joins documents × attributes, bucket stats, mixture sampling | queries |
| Tokenize | HF **tokenizers** (Rust) or GitHub **bpe** (rust-gems, MIT, ~10× faster encode per its docs) | BPE train + encode | writer → `uint32 .npy` memmap shards (OLMo-core/Megatron-style), zstd-seekable via **zeekstd** if we compress: ~150 lines |
| Orchestration | dolma CLI (Python front, Rust core) **or** a `justfile`/shell chain of the binaries above | — | thin Rust/Python driver |
| Training (proxies) | PyTorch + OLMo-core / torchtitan; open Muon implementation | not Rust (GPU-bound) | — |
| Eval | lm-eval-harness / OLMES via `runs/` | — | — |

Our own code is ~1–2k lines in total; everything heavy is reused. Ai2 runs this exact stack (datamap-rs + duplodocus) for OLMo 3, so the configs are a tested starting point, and our outputs stay comparable with Dolma 3.

Known reuse risks:
- datamap-rs says remote (S3) streaming is "finnicky"; it wants local NVMe. That fits a home box.
- duplodocus README build path is inconsistent (`cd dedup-tool`); check before building.
- askalono and suffix-array dedup are archived: pin versions.
- No ready Rust PII tool: use datamap `regex_line_modifier` + a secrets regex list (gitleaks rules, MIT) as config.

## 6. Goal: beat Dolma 3 (OLMo 3) and SmolLM3 data at equal proxy budget, fully open
**Why these rivals.** Both publish their full recipe, so a comparison is apples to apples.
- Dolma 3 Mix: 5.93T tokens for Olmo-3-7B, then Dolmino 100B and Longmino 50B (registry `model_datasets`).
- SmolLM3: 11.1T tokens. The stage-1 mix is 85% web (12% multilingual), 12% code and 3% math, rising to 63/24/13 in the decay phase. Web is FineWeb-Edu + DCLM + FineWeb-2(-HQ), code is The Stack v2 + Stack-Edu, math is FineMath/InfiWebMath/MegaMath (registry `training_stages`).

**Arena** (fixed, written down before any run):
- *Recipe:* DataDecide (Ai2, ODC-BY). OLMo architecture at 60M and 150M (1B only if ever affordable), DataDecide's token budgets, LR and batch, and the OLMo tokenizer, so that DataDecide's 25 published corpora × sizes × seeds are **free baselines** (DCLM, FineWeb-Edu, Dolma 1.7, C4, RefinedWeb, ...). DataDecide's finding: 150M ranking predicts the 1B winner in ~80% of pairs, and continuous likelihood metrics (not accuracy) are the predictive signal at small scale.
- *Our baselines to train* (absent from DataDecide): a "Dolma 3 Mix" sample and a "SmolLM3 stage-1 mix" sample, at the same token count and the same source proportions as published.
- *Eval:* OLMES / DataDecide metric set: MMLU, ARC-E/C, HellaSwag, PIQA, WinoGrande, CSQA, SIQA, OBQA, BoolQ, plus MBPP and HumanEval. Report likelihood-based and accuracy-based scores, and bits-per-byte on held-out web/code. 3 seeds per data recipe at 60M, 1–2 at 150M.
- *Equal budget* means the same arch, tokens, tokenizer, schedule and seed set. Only the data differs.
- *Win condition:* our mix beats both rivals on the macro average outside seed noise (DataDecide reports seed variance; use their spread). Also no loss > noise on the code subset. Everything is published: manifests, configs, code and the data itself or exact reconstruction scripts. That is true OSS by our bar.
- *Where we try to win* (the ablation list): PDF long-docs via VLM OCR; the implicit-duplication / LLM-text filter (needs a modern-generator detector, see the classifier finding below); rewriting mid-quality buckets instead of dropping them; a better code mix (commits/diffs, repo-ordered); dedup that keeps the best cluster member rather than an arbitrary one; mixture search on 60M proxies.

**Compute** (4090 at ~66 effective TFLOPS; ryzen only with the owner's go):
- 60M × ~6B tokens ≈ 2e18 FLOPs ≈ **~9 h**.
- 150M × ~15B tokens ≈ 1.4e19 FLOPs ≈ **~2.5 days**.
- 1B × 100B ≈ 6e20 FLOPs ≈ 100 days: out of reach, so we rely on the 150M→1B predictivity.
- Program: ~10 recipes × 3 seeds × 60M (~11 GPU-days) + 3–4 finalists × 150M (~10 GPU-days).

**Data volume reality** (measured on the slice, 2026-11-26): one ~590 MB CC WARC piece gave 2.39M clean English tokens with the dclm config (0.4% of WARC bytes). For the web share of a 15B-token run (~10B tokens) that means ~4,000 WARC pieces ≈ ~4–5 TB download, or about 1 full crawl's 10% sample. This needs a fast link (not the hostel), so ryzen or another box downloads. Code and math come from Stack-Edu / FineMath, where reprocessing with our dedup and decon is allowed and still counts as our recipe if the deltas are documented.

**Slice findings so far** (`conveyor/reports/`):
- extraction beats CC WET text on 4/5 sampled pages
- dclm heuristics keep 58% of English pages
- intra-file dedup removes only ~2%; dedup gains appear across files and crawls
- our fastText edu classifier is weak (binary F1 0.57 vs 0.82 for the FineWeb-Edu embedding classifier), and its top-scored pages are SEO-style LLM-looking explainers
- the fastText LLM-text detector (MAGE, 2022–23 generators) flags 25% of 2019 human pages, so it is unusable as a filter
- OpenCode Go labelling pilot (`conveyor/reports/label_pilot.json`):
  - deepseek-v4.1-flash costs $0.19 list per 1k docs with 0% parse failures. 100k docs ≈ $19 ≈ 1–2 five-hour windows; the real limit is the 429 rate limit (~1 doc/s), so ~28 h per 100k.
  - Agreement on edu vs kimi-k3: Spearman 0.71; vs glm-5.3: 0.55. On LLM-text likelihood, the LLMs agree with each other at 0.88–0.90.
  - Our fastText edu vs LLM edu: 0.60. Our fastText aigen vs LLM llm-likelihood: 0.05, i.e. useless.
  - 44% of English slice pages score ≥4 on LLM-generated likelihood. The implicit-duplication problem is real and large in 2026 CC.
  - Plan: train both classifiers on Go labels instead (deepseek-v4.1-flash bulk labels, kimi-k3 audit set of a few hundred docs).
- the two biggest research gaps are (1) a modern machine-text detector and (2) a stronger quality classifier (embedding-based, or Qwen3.8 labels)

## 7. Next steps (each small)
1. Pick the slice: 1 recent CC snapshot (WET) + Stack v2 subset + FineMath. Decide disk location (needs ~15 TB scratch).
2. Build the reused tools (`cargo build --release`: fastwarc/resiliparse, datamap-rs, duplodocus, bff). Run Ai2's `datamap-rs/configs/dclm` + duplodocus `minhash-memory` on 1 CC WARC file (~1 GB) end-to-end into Dolma format. Only then write glue: a WARC→Dolma extractor (~200 lines over resiliparse) and a token-shard writer.
3. Trainer: reproduce one DataDecide 60M run (same corpus, e.g. DCLM-baseline sample) on the 4090 and match its published loss/metrics within seed noise. That validates our trainer before any comparison counts. Then train the Dolma 3 and SmolLM3 sample baselines.
4. Annotation: Qwen3.8 rates 100k docs → train fastText → buckets.
5. Implicit-duplication classifier (the DeepSeek hint) as our first novel ablation.
6. Do not wake ryzen without asking. Every GPU step needs the owner's go.
