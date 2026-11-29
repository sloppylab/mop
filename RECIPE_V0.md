# RECIPE_V0: v0 pretraining data recipe (step 2 of zoo/docs/PLAN_V0_RECIPE.md)

Written 2026-11-29. Goal (DS_SCALE_PLAN.md section 0.3): beat OLMo 3 (Dolma 3) and SmolLM3 data at equal proxy budget, fully open.
This is a **starting point for proxy experiments, not a claim that it wins.** Nothing here was run by us (owner rule: no own bench runs).

Traceability: `ds N` = row in `datasets`, `qe N` = row in `dataset_quality_evals`, `ps N` = row in `pipeline_steps`, `dc` = `dataset_components`
(Postgres schema `live`, db `zoo`). Live side-by-side view: zoo catalogue `#/recipe` (API `/api/recipe`). Quality evals are comparable only
inside one setup (same paper, table, harness, model size, token budget); cross-paper = "untested".

## 1. Targets side by side

| | SmolLM3 (model `smollm3-3b`) | OLMo 3 7B (model `olmo-3-1025-7b`) |
|---|---|---|
| Stages (`training_stages`) | 8T + 2T + 1.1T (WSD), then 50B (4k-32k) + 50B (32k-64k) long context, then 35B x 4 epochs reasoning mid-train (140B) | 5.93T Dolma 3 Mix, 100B Dolmino mid-train, 50B Longmino |
| Pretraining tokens | 11.1T (check: SmolLM3 blog says 11T) | 5.93T (check: "6T") |
| Mix datasets | ds 417, 418, 419 (stages 1-3), ds 420, 421 (long context), ds 422 (reasoning) | ds 196 (Dolma 3 Mix 6T, 7B), ds 197 (Dolmino 100B), ds 199 (Longmino 50B) |
| Main web source | DCLM-Baseline 37% / 33% / 29.8% (stage 1/2/3), FineWeb-Edu 33.3% / 30% / 19.9%, FineWeb2 12% (dc rows of ds 417-419) | Common Crawl 76.07% = 4.51T tokens (dc of ds 196) |
| Code | Stack-Edu 10.98% / 11.73% / 21.05%, plus StarCoder2 PRs, Jupyter, Kaggle, GitHub issues | Stack-Edu (rebalanced) 6.89% = 409B |
| Math | FineMath 3+/4+, InfiWebMath, MegaMath (web-pro, text-code, QA), OpenMathInstruct-2, OpenMathReasoning, TinyGSM-MIND | FineMath 3+ 2.56% = 152B |
| Science / PDFs | peS2o 2% -> 0.2% | olmOCR science PDFs 13.57% = 805B, arXiv 0.86% |
| Reference | Wikipedia 0.1%, StackExchange 0.4% | Wikipedia + Wikibooks 0.04% |
| Data dates | not recorded for the mixes (unknown) | pool to 2024-12 (ds 195, 196) |
| Licence | not recorded on the mix rows; components mostly odc-by / cc-by-4.0, Stack-Edu per-file-permissive | odc-by (ds 196) |
| Tokenizer | Llama 3.2 tokenizer, vocab 128,256 (Llama 3.2 community licence, not OSI) | Dolma2-based, vocab 100,278 |
| Architecture | GQA (16 heads, 4 KV), RMSNorm, SiLU, RoPE + NoPE, tied embeddings, no QK-norm recorded | MHA (32/32) with sliding window, RMSNorm, SiLU, RoPE + YaRN, QK-norm, untied |
| LR | peak 2e-4, WSD, warmup 2,000, batch 2.36M tokens, decay to 0 over the last 10% (ts 418-420) | peak 3e-4, min 3e-5, modified cosine, warmup 2,000, batch 4.19M tokens (ts 378) |

Token-weighted domain shares over all stages with a recorded mix (domains by name rules in `py/recipe_api.py`; SmolLM3 98.8% of tokens
covered, OLMo 98.4%): SmolLM3 web 77.7 / code 14.1 / math 4.9 / science 1.7; OLMo 3 web 74.2 / code 6.7 / math 2.6 / science 14.4.
Gaps shown as unknown in the page: Dolmino 7B composition (ds 197 has no component rows), SmolLM3 reasoning mid-train shares (ds 422), data dates and
licences of the SmolLM3 mix rows.

## 2. Candidate pool per slice

Rule: best open dataset by **within-paper** evidence; licence must be open (odc-by, cc-by, apache, mit, cc0, per-file permissive). Dropped:
Nemotron-CC (ds 142: only "Common Crawl terms of use", no dataset licence), Nemotron-CC-v2 / Math-v1 / Pretraining-Code-v1 (ds 173, 174, 176: NVIDIA agreements),
The Stack v2 (ds 134: per-file source licences, "other"), Common Corpus (ds 191: per-document licence, tag unset).

### Web (about 75% of both targets)
| Candidate | Licence / dates | Within-paper evidence |
|---|---|---|
| DCLM-Baseline (ds 133) | cc-by-4.0; data to 2022 (underlying Common Crawl terms apply) | DCLM paper, 1B-1x (1.4B / 28.8B tokens), CORE: 30.2 vs FineWeb-Edu 26.6 vs Dolma v1 25.8 vs RedPajama 25.7 (qe 34, 31, 28, 25); 7B-1x CORE 44.8 vs RefinedWeb 39.7 vs FineWeb-Edu 38.7 (qe 67, 64, 61). Nemotron-CC Table 5 (8B / 1T): DCLM 57.0 vs FineWeb-Edu 53.2 aggregate (qe 314, 292) |
| FineWeb-Edu (ds 118) | odc-by; 2013-05-13 to 2025-06-23 | beats DCLM in two setups: DCLM 400M-1x CORE 18.3 vs 18.0 (qe 16, 13); SmolLM2 Table 1 (1.7B / 350B) MMLU 37.5 vs DCLM 35.5 (qe 381, 387). Loses at 1B-1x and 7B-1x. Contested, see experiment 1 |
| FineWeb (ds 117) | odc-by; same dates | baseline; Common Pile Table 9 (1.7B / 28B) aggregate 43.7 vs OSCAR 40.9 vs Common Pile 40.8 (qe 1287, 1279, 1263) |
| Dolma 3 Common Crawl (inside ds 196) | odc-by; to 2024-12 | **no registry row compares it with any other corpus** (no `dataset_quality_evals` rows for ds 194-199): untested. Its own paper is arXiv 2512.13961 |
| DataDecide reference (151.9M / 14.7B and 1.18B / 100B; OLMES-10 macro avg) | n/a | 150M: DCLM-Baseline (QC FW 3%) 46.41 (qe 1026) > FineWeb-Edu 44.34 (qe 1202) > DCLM-Baseline 43.86 (qe 960) > C4 41.13 (qe 949) > Dolma1.7 39.78 (qe 1081). 1B: Falcon+CC (QC Orig 10%) 59.51 (qe 901), DCLM-Baseline (QC 20%) 59.10 (qe 686), DCLM-Baseline 57.89 (qe 662), FineWeb-Edu 57.42 (qe 925), Dolma1.7 53.70 (qe 793). Note the 150M ranking differs from the 1B ranking |
| Multilingual: FineWeb2 (ds 49), FineWeb2-HQ (ds 132) | odc-by; to 2024-04 / 2024 | Enhancing Multilingual, Table 6, French, average rank (lower is better): FW-2 3.167, FW-2D 2.722, HQ 2.056 (qe 513, 523, 533). SmolLM3 uses 12% FineWeb2; Dolma 3 is English only |

v0 pick for the web slice: **no winner declared**; DCLM-Baseline and FineWeb-Edu are the evidence-backed candidates, Dolma 3 CC is the unproven one. All three enter experiment 1.

### Code
Stack-Edu (ds 135, per-file-permissive, data to 2023-09-06) over StarCoder2Data (ds 410): SmolLM2 Table 2 (1.7B / 200B tokens) HumanEval Python 25.6 vs 20.7 (qe 406, 405), MultiPL-E C++ 24.8 vs 16.7 (qe 408, 407), Java 22.7 vs 17.6 (qe 412, 411), JS 22.4 vs 18.2 (qe 410, 409). Both targets use it (7% vs 11-21%). Share is the open question, not the source.

### Math
MegaMath-Web-Pro (ds 60, odc-by, 2014-04-07 to 2024-11-11) tops MegaMath Table 21 (1.1B / 55B): Aggregate Core 43.3 vs FineMath 4+ 39.0 vs FineMath 3+ 35.1 vs InfiMM-WebMath 30.8 vs OpenWebMath 26.6 (qe 563, 575, 599, 623, 647); GSM8K 24.1 vs 21.1 (qe 554, 566). Caveat: same authors as MegaMath. FineMath (ds 59, odc-by) is the second, and is what Dolma 3 uses (3+, 2.56%); SmolLM3 uses both.

### Other (science PDFs, reference, synthetic)
- olmOCR science PDFs (13.57% of Dolma 3) vs peS2o (ds 50, odc-by, to 2023-01-03; SmolLM3 2% then 0.2%): **untested**, no registry rows.
- Wikipedia: negligible share in both (0.04-0.1%).
- Synthetic rewrite (Nemotron-CC Table 10, 8B / 1T): HQ-Synthetic 56.7 vs HQ-Base 55.8 aggregate (qe 380, 369), MMLU 53.6 vs 53.4. The dataset itself is dropped on licence, so the idea (LLM rewriting of high-quality web) is a candidate, the data is not.
- Fully-licensed fallback: Common Pile / Comma (ds 270): 40.8 vs FineWeb 43.7 at 1.7B / 28B (qe 1263, 1287). Licence per source is clean, dates unknown.

## 3. Filters and dedup (settings with sources)

| Step | Dolma 3 (ds 195) | FineWeb (ds 117) | FineWeb2 (ds 49) | DCLM (ds 133) |
|---|---|---|---|---|
| Heuristics | datamap-rs DCLM-style rules, URL blocklist; removes 76% of the pool (ps 989) | URL blocklist, MassiveText, all C4 filters except terminal punctuation, custom thresholds (ps 1266-1271) | FineWeb filters with `char_dup_ratio` 0.1, paragraph repetition filters off (ps 1101, 1105, 1106) | RefinedWeb reproduction (UT1 / LDNOOBW banlists) (ps 1299) |
| Exact dedup | 128-bit hash, per-dump then global, removes ~67% (ps 991) | none recorded | none recorded | none recorded |
| Fuzzy dedup | MinHash p50k, 5-gram, 26 bands x 11, Jaccard 0.8, keep most recent, 23% removed (ps 992); bsade suffix array, 500+ bytes, 14% of bytes (ps 993) | per-crawl (per-snapshot) MinHash (ps 1269) | MinHash per language, global (ps 1104) | Bloom filter BFF, min_ngram_size 13 (ps 1300) |
| Quality | WebOrganizer 24 topics x quality buckets, quality-aware upsampling up to 7x (ps 994) | none (the Edu variant adds an educational classifier, ds 118) | per-language GlotLID thresholds (ps 1103) | fastText on OpenHermes 2.5 + ELI5, keep top 10% (ps 1301) |
| Decontamination | see SmolLM3 FineMath: 13-gram vs GSM8K, MATH, MMLU, LCS 0.6 (ps 1126) | | | |

Ideas graph evidence (zoo `#/ideas`, counts of papers / measured claims): global deduplication 2 / 14, minhash deduplication 1 / 8, single-dump deduplication 1 / 3,
educational-quality filtering 1 / 3, n-gram benchmark decontamination 2 / 2, pretraining data mixture 3 / 0 (asserted only).
The dedup scope claim is contested (FineWeb: per-crawl beats global; FineWeb2 and Dolma 3: global), so it is a proxy experiment, not a choice.

## 4. Proxy experiments, ranked by how much they would change the mix

Setup for all: DataDecide-style, 152M params / 14.7B tokens (the 150M row family in `dataset_quality_evals`, 151,900,000 params, 14,745,600,000 tokens), metric OLMES-10 macro average, several seeds. 150M picks the 1B winner about 80% of the time (DataDecide), so confirm the top two at 1B only if the owner agrees to the cost.

1. **Web core: Dolma 3 CC vs SmolLM-Corpus vs DCLM-Baseline vs FineWeb-Edu** (affects about 75% of the mix; the only slice where our two targets use different data and no registry row compares them). Arms: Dolma 3 CC (ds 196 `common_crawl`), SmolLM-Corpus (ds 273, FineWeb-Edu dedup + Cosmopedia v2 + Python-Edu), DCLM-Baseline (ds 133), FineWeb-Edu (ds 118). Anchors that already exist in DataDecide so our harness can be checked against published numbers: Dolma1.7 39.78 (qe 1081), DCLM-Baseline 43.86 (qe 960), FineWeb-Edu 44.34 (qe 1202) at 150M. If our reruns of the anchors are not within the published spread, stop.
2. **Dedup scope** on one fixed pool: per-snapshot MinHash vs global exact + MinHash vs global + bsade (Dolma 3 order). Changes the pool size by a factor of several (Dolma 3: 67% exact + 23% fuzzy removed).
3. **Quality filter**: DCLM fastText top 10% vs FineWeb-Edu classifier vs Dolma 3 quality-aware upsampling (max 7x) on the same deduplicated pool. DataDecide shows the filter choice moves 150M scores by about 2.5 points (44.34 to 46.41).
4. **Code share**: Stack-Edu at 7% (Dolma 3) vs 11% (SmolLM3 stage 1) vs 21% (SmolLM3 stage 3); and math: MegaMath-Web-Pro vs FineMath 4+ (evidence above is by the MegaMath authors).
5. **Science PDFs**: olmOCR PDFs 13.6% vs peS2o 2% vs none, replaced by web. No evidence anywhere in the registry.
6. **Late-stage upsampling**: flat mix vs SmolLM3-style decay-stage mix (stage 3: Stack-Edu 21%, math up) at fixed total tokens.

## 5. Not done / open

- SmolLM3 mix licences and dates, the Dolmino 7B composition (ds 197) and the reasoning mid-train shares (ds 422) are missing in the registry: step 1 of PLAN_V0_RECIPE.
- The domain buckets in the page come from name rules, not from labelled data; treat the percentages as indicative.
- The ideas graph still has few data-curation papers; the evidence counts above are lower bounds.
