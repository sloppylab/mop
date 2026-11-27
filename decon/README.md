# decon: decontamination reference set (Dolma format)

Eval-set items (question + choices/context + answer; code + tests for code benches) from public HF datasets, one Dolma file per benchmark.

- **106 benchmarks, 309,244 items**, 814 MB text, 100 MB zstd in `documents/`.
- Unique 13-grams (normalization below): per-bench sum 57,391,270, union 56,104,338 (`ngrams13.json`).
- Selection: registry benchmarks with `benchmark_info.headline=1` (56) union those with `eval_results` rows (414) = 445 registry benchmarks (25 are both), plus the standard proxy suite (33 benches, 32 got data + gpqa via public CSV). Registry benches map to HF datasets via `hf_dataset_id` or `benchmark_links(kind=dataset)`; 316 of 445 have no HF dataset link and are skipped.
- `MANIFEST.json`: bench, repo, revision (HF main commit SHA; gpqa = sha256 of CSV), license (from the HF card, may be null), items, text_bytes, zst_bytes, per-split counts, configs, tokens, unique_13grams, group (proxy-suite|registry), registry ids. `skipped.json`: every non-covered bench with reason.
- Files: `documents/<bench>.jsonl.zst`, `raw/<bench>/` (downloaded parquet/json, 1.9 GB, deletable), `build_decon.py` (rebuild; `--resume`, `--finalize`), `finalize_partial.py`, `bff_input/*.jsonl.gz` (gzip copies for bff), `decon.bff` (prebuilt bloom filter, 343 MB), `build.log`.

Doc format: `{id:"<bench>/<split>/<idx>", text, source:"decon:<bench>", added, created, metadata:{bench, split, hf_repo, revision, config}}`. Only test/validation/dev-like splits for registry repos (train-only repos use whatever the repo ships, capped; repos >30k rows treated as training corpora and skipped). Proxy-suite benches use explicit splits (e.g. MMLU test+validation+dev, HellaSwag/PIQA/WinoGrande validation+test, GSM8K test, MBPP test+validation+prompt). Unlabeled test splits (hellaswag/winogrande/piqa/CSQA test) have no answer text.

## Covered

Proxy suite: gpqa_diamond, mmlu, mmlu_pro, arc_easy, arc_challenge, hellaswag, piqa, winogrande, boolq, openbookqa, commonsenseqa, siqa, gsm8k, math_500, math_full, aime_2024, aime_2025, aime_2026, humaneval, humaneval_plus, mbpp, mbpp_plus, bbh, drop, triviaqa, nq_open, squad, squad_v2, cruxeval, ds1000, multipl_e, swebench_verified, ifeval.

Registry-derived (73): joschka_big_bench_hard, futuresearch_ai_btf_3, tencent_cl_bench, tencent_cl_bench_life, finzdata_forecast_bench, oitaaa_gdp_pdf, openai_gdpval, lthn_livebench, sapiens_technology_simple_bench, google_simpleqa_verified, harborframework_terminal_bench, scaleai_swe_bench_pro, claw_eval_claw_eval, llamaindex_parsebench_2, agents_last_exam_agents_last_exam, llamaindex_extractbench, harborframework_terminal_bench_2_1, allenai_ifbench_test, vclab_polyu_omnicompass, internlm_wildclawbench, matharena_aime_2026, joelniklaus_lexam_hard, intelligencelab_long_horizon_terminal_bench, swe_bench_swe_bench_multilingual, benchflow_skillsbench, mme_benchmarks_video_mme_v2, mbzuai_longshot_bench, matharena_hmmt_feb_2026, delores_lin_mdpbench, actava_chi_bench, internscience_researchclawbench, likaixin_screenspot_pro, crosbylegal_redlinebench, swe_bench_swe_bench_multimodal, ondevicemednotes_healthbench, tonychenxyz_livecodebench, codelion_simpleqa_verified, harborframework_terminal_bench_2_0, upstagesharespace_automationbench, sunblaze_ucb_cybergym, unipatai_babyvision, sec_bench_sec_bench_pro, ai_for_good_lab_global_mmlu_lite, eit_nlp_mmau, google_deepsearchqa, maxwell_jia_aime_2024, eleutherai_drop, jobbench_job_bench, handshake_ai_research_bankertoolbench, josancamon_paperbench, meta_agents_research_environments_gaia2, scaleai_multichallenge, vals_ai_finance_agent, mmmu_mmmu, zai_org_zclawbench, qwen_recreationbench, gsma_leaderboard, wis_k_instruction_following_eval, scaleai_scipredict, rise_agi_prbench, scaleai_fortress_public, harborframework_terminal_bench_science, joschka_wmdp, cais_wmdp, futurehouse_lab_bench, ikala_tmmluplus, minimaxai_octocodingbench, minimaxai_vibe, tracelite_ai_tracetrial_bench, salesforce_apigen_mt_5k, futurema_dramabench, final_bench_metacognitive, yipenggao_3dcodebench.

Per-benchmark counts are in `MANIFEST.json`; GPQA Diamond comes from the public simple-evals CSV (the gated Idavidrein/gpqa repo is not used).

## Skipped

- **no public HF dataset link in registry**: 316 registry benchmarks (mostly leaderboards, Elo/index scores, private or non-HF benchmarks: LMArena, ARC-AGI, AA indices, FrontierMath, SWE-bench Pro...). Full list with registry ids in `skipped.json`.
- **gated (needs HF token)** (14): datacurve_deep_swe, cais_hle, cais_hle_rolling, facebook_multiloko, facebook_mmi, hkust_nlp_toolathlon, google_physical_engineerings_last_exam, collinear_ai_cwe_bench, mercor_apex_agents, collinear_ai_yc_bench, artpark_iisc_vaani_benchmark_v1_0, jonathan_roberts1_zerobench, scaleai_distressbench, scaleai_drugdiscoverybench
- **deferred: not processed before cutoff (slow network)** (14): meituan_longcat_wbench, tiiuae_pbench, programbench_programbench_tests, agents_last_exam_agents_last_exam_reference, keepaceai_movebench, agents_last_exam_agents_last_exam_data, multimodalart_decision_index_leaderboard, harborframework_terminal_bench_science_lfs, frontieror_frontieror, benchflow_skillsbench_leaderboard, multimodalart_decision_index_vision_leaderboard, zlab_princeton_sweeper_bench_traces, menlo_asimov_locomotion_bench, mackelab_benchmarking_sbi_runs
- **no readable data files** (5): manishs_ale_bench, ybisk_piqa, paddlepaddle_real5_omnidocbench, xantheocracy_scicode_mirror, tasl_lab_uniocc
- **deferred: size (file >30MB, slow network)** (4): livecodebench, ciawevy_geobench, mmmu_mmmu_pro, moonshotai_perceptionbench
- **not an eval set** (4): openai_mmmlu, llamaindex_parsebench, nguha_legalbench, anthropic_claude_protein_binder_design
- **not an eval set (training corpus)** (2): modotte_codex_2m_thinking, shadena_mathnet
- **deferred: size (slow network)** (2): qwen_agentworldbench, hongzhuyi_vdebench
- **not an eval set (time-series pretraining corpus, 0 text 13-grams)** (1): salesforce_giftevalpretrain

Notes on skips: `livecodebench` (livecodebench/code_generation_lite) and `cais/hle` (gated), `mmmu_pro`, `qwen_agentworldbench` etc. are to be fetched later; the network was too slow, so no single download over 30 MB was accepted (`deferred: size`) and the last 14 registry repos were not reached (`deferred: not processed`). Re-run `.venv/bin/python -I build_decon.py` (with `HF_TOKEN` for gated sets and a higher `FILE_CAP`) to fill them in; downloaded raw files are cached. HLE and other gated sets need an accepted-terms token.

Known weak spots: registry-derived items use a generic formatter (all text fields except ids/urls/metadata concatenated), so some agentic benches contain tool/trace text. Some registry repos only expose a train split that is the benchmark itself; those are included when <=30k rows.

## Normalization (13-gram stats, `ngrams13.json`)

Lowercase, tokens = maximal runs of unicode alphanumerics (regex `[^\W_]+`, punctuation dropped, underscores split), 13-gram = 13 consecutive tokens, counted per item (never across items). Items with <13 tokens contribute no 13-grams. This is the DCLM/OLMo-style decon normalization used for the numbers here.

**bff differs**: it does not lowercase and tokenizes with Unicode word boundaries (`split_word_bounds`, whitespace tokens dropped, punctuation kept as tokens), works per paragraph (newline-split) unless `--whole-document`, and only reads `*.json*.gz`. Its internal counts will be somewhat larger than ours; use ours only for sizing (`--expected-ngram-count`).

## Feeding bff (vendor/bin/bff = revbucket fork, read-only mode)

Built and tested (26 s, 359 MB filter; sparsity 0.29):

```
# 1. gzip copies (bff only reads .json*.gz); already in bff_input/
# 2. prime the filter from the decon set (threshold 1.0 => nothing removed)
vendor/bin/bff bff --inputs conveyor/decon/bff_input --output-directory /tmp/bff_prime \
  --bloom-filter-file conveyor/decon/decon.bff --expected-ngram-count 100000000 --fp-rate 1e-6 \
  --min-ngram-size 13 --max-ngram-size 13 --filtering-threshold 1.0 --no-progress

# 3. read-only decontamination of a corpus shard: attribute files only, filter not modified
vendor/bin/bff bff --inputs <corpus dir of .jsonl.gz> --output-directory <attrs out> \
  --bloom-filter-file conveyor/decon/decon.bff --expected-ngram-count 100000000 --fp-rate 1e-6 \
  --min-ngram-size 13 --max-ngram-size 13 --filtering-threshold 0.8 \
  --no-update-bloom-filter --no-save-bloom-filter --annotate-attribute-only --no-progress
```

`--min-ngram-size 13` keeps short paragraphs (answer-option lines, <13 tokens) out of the filter, which avoids false positives on common short strings. For document-level tags add `--whole-document` in both steps (n-grams then span lines). `--expected-ngram-count/--fp-rate` are baked into the filter at creation; step 3 must pass the same values. Self-test: running step 3 on gsm8k itself flagged 79% of text, as expected.
