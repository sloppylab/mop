# decon v2: cleaner decontamination reference

`decon/decon_v2.bff` (bloom filter, 359 MB) replaces `decon/decon.bff`. Built by `decon/build_decon_v2.py` from `decon/documents/` (the v1 Dolma reference, one concatenated text per item; `raw/` is gone, so fields are identified from the text layout, not from the parquet columns). Cleaned reference text: `decon/bff_input_v2/<bench>.jsonl.gz` (48 MB). Validation: `decon/validate_v2.py` -> `reports/decon_v2.json`. Per-bench counts: `decon/v2_stats.json`.

## Why v1 gave false positives
The 5 slice hits of v1 came from four paragraphs inside registry-derived agentic traces: the Amazon Associates disclaimer (tencent_cl_bench), the Anubis/JShelter bot wall and an iOS-simulator tool description (zai_org_zclawbench), `Content-Type: application/json; charset=utf-8` (swe_bench_pro / multimodal patches). All four are gone from the v2 reference because of the field policy (below), not because of the web-frequency rule.

## Per-benchmark field policy
v1 items are all text fields concatenated, one per line. Without the original columns the policy is by layout:

- **full** (62 benches): items are already Q/A-shaped (question + options/context + answer, or code prompt + solution + tests); every line kept (lines > 6000 chars dropped). Proxy suite: aime_2024, aime_2025, aime_2026, arc_challenge, arc_easy, bbh, boolq, commonsenseqa, cruxeval, drop, ds1000, gpqa_diamond, gsm8k, hellaswag, humaneval, ifeval, math_500, math_full, mbpp, mbpp_plus, mmlu, mmlu_pro, multipl_e, nq_open, openbookqa, piqa, siqa, squad, squad_v2, triviaqa, winogrande. Registry: the QA-like ones (ai_for_good_lab_global_mmlu_lite, allenai_ifbench_test, cais_wmdp, codelion_simpleqa_verified, eit_nlp_mmau, eleutherai_drop, finzdata_forecast_bench, google_deepsearchqa, google_simpleqa_verified, gsma_leaderboard, ikala_tmmluplus, joelniklaus_lexam_hard, joschka_big_bench_hard, joschka_wmdp, likaixin_screenspot_pro, lthn_livebench, matharena_aime_2026, matharena_hmmt_feb_2026, maxwell_jia_aime_2024, minimaxai_vibe, mme_benchmarks_video_mme_v2, mmmu_mmmu, oitaaa_gdp_pdf, qwen_recreationbench, sapiens_technology_simple_bench, scaleai_scipredict, tonychenxyz_livecodebench, unipatai_babyvision, vals_ai_finance_agent, vclab_polyu_omnicompass, wis_k_instruction_following_eval).
- **head** (41 benches, agentic / long-document / multi-field): only the task statement = the first 3 prose paragraphs (>= 13 tokens, <= 1500 chars total; swebench_verified: first 12 paragraphs / 5000 chars = the issue text). If the item is a chat transcript (first line system/user/human) it starts after the first `user`/`human` line, so system prompts and tool specs are skipped. Lines that look like JSON (`{`/`[`), diffs (`diff`, `index`, `---`, `+++`, `@@`, `+`/`-` lines), indented code, fenced code, html comments, or have < 50% alphabetic tokens are not prose and are skipped, which removes traces, tool results, patches and test files. Benches: actava_chi_bench, agents_last_exam_agents_last_exam, benchflow_skillsbench, claw_eval_claw_eval, crosbylegal_redlinebench, delores_lin_mdpbench, final_bench_metacognitive, futurehouse_lab_bench, futurema_dramabench, futuresearch_ai_btf_3, handshake_ai_research_bankertoolbench, harborframework_terminal_bench, harborframework_terminal_bench_2_0, harborframework_terminal_bench_2_1, harborframework_terminal_bench_science, intelligencelab_long_horizon_terminal_bench, internlm_wildclawbench, internscience_researchclawbench, jobbench_job_bench, josancamon_paperbench, llamaindex_extractbench, llamaindex_parsebench_2, mbzuai_longshot_bench, minimaxai_octocodingbench, ondevicemednotes_healthbench, openai_gdpval, rise_agi_prbench, salesforce_apigen_mt_5k, scaleai_fortress_public, scaleai_multichallenge, scaleai_swe_bench_pro, sec_bench_sec_bench_pro, sunblaze_ucb_cybergym, swe_bench_swe_bench_multilingual, swe_bench_swe_bench_multimodal, swebench_verified, tencent_cl_bench, tencent_cl_bench_life, tracelite_ai_tracetrial_bench, upstagesharespace_automationbench, yipenggao_3dcodebench.
- **zjson** (zai_org_zclawbench): item is a JSON chat array; the first user message is decoded and treated as head.
- **skip** (2): humaneval_plus (prompt/solution identical to humaneval, the rest is 66 KB/item of test-input literals), meta_agents_research_environments_gaia2 (truncated 100 KB JSON scenario state, no separable task text).
- Benches that end with 0 usable items: gsma_leaderboard, qwen_recreationbench (numbers/ids only), harborframework_terminal_bench_2_0 (hashes/numbers; v1 flagged 45% of it, all junk), plus the 2 skips. llamaindex_extractbench / parsebench_2, tracelite, internlm_wildclawbench and yipenggao_3dcodebench shrink to a few percent (their text is JSON/ids; the prose part is small).

## Cleaning rules applied to the kept paragraphs
Tokenizer for the rules is a regex approximation of bff's (whitespace dropped, punctuation kept, case kept); the final filter itself is built by bff.

1. **R2 cross-bench**: drop a paragraph (>= 13 tokens) that occurs in >= 3 different benchmarks. Derivative copies count once (mmlu/mmlu_pro/global_mmlu_lite, mbpp/mbpp_plus/multipl_e/humaneval, drop pair, bbh pair, wmdp pair, aime set, simpleqa pair, math pair, ifeval trio, terminal-bench set, swe set, squad pair, tencent pair, claw set); without that exemption MMLU, MBPP, etc. would delete their own genuine items. Dropped: 8 paragraphs (after R6/R7 took the generic ones).
2. **R3 same-bench repeats** (template/system-prompt paragraphs): drop a paragraph occurring in >= 20 items of the same bench. Applied only to head/zjson benches and 4 template-prone full benches (tonychenxyz_livecodebench, lthn_livebench, eit_nlp_mmau, ai_for_good_global_mmlu_lite); never to passage-sharing QA benches (squad, drop, mmlu...). Dropped: 16600.
3. **R4 web-common**: drop a paragraph where >= 50% of its 13-grams occur in >= 2 documents of the web corpus (`data/dolma/cc_raw/documents`, 13353 docs, 80891 distinct 13-grams seen in >= 2 docs). Dropped: 0 paragraphs in the final build (3 to 9 depending on rule order). With only 13k web docs this rule is weak; the field policy and R6/R7 do the real work. It becomes useful with a bigger web set (re-run the script with more shards).
4. **R5**: drop paragraphs > 6000 chars.
5. **R6 low information**: drop paragraphs with < 4 alphabetic tokens or < 5 distinct tokens (separator lines, number runs, `?????`). Dropped: 59050. Needed because a raw-web probe showed v1 and the first v2 draft flagging every page with a `-----` ruler or `1 2 3 ... 20`.
6. **R7 squash**: collapse runs of >= 4 identical punctuation characters or identical tokens to 3 (so no 13-gram of pure separator exists in the filter).
7. **Reflow paragraph** (addition for recall): for `full` benches each item with > 1 line also gets its lines joined with spaces as one extra paragraph (202666 items). bff n-grams never cross a newline, so without it an MCQ item pasted as running text is invisible. Cost: filter holds ~2x the n-grams.

Totals: 309,244 items in, 241,763 with something left; flaggable (>= 13 token) paragraphs 753,940 -> 678,282; cleaned text 287 MB (incl. reflow copies).

## Exact bff params (same style as README.md)
```
# 1. build the filter from the cleaned reference (threshold 1.0 => nothing removed)
vendor/bin/bff bff --inputs conveyor/decon/bff_input_v2 --output-directory /tmp/bff_prime2 \
  --bloom-filter-file conveyor/decon/decon_v2.bff --expected-ngram-count 100000000 --fp-rate 1e-6 \
  --min-ngram-size 13 --max-ngram-size 13 --filtering-threshold 1.0 --no-progress
# 2. read-only check of a corpus (identical to v1 except the filter file)
vendor/bin/bff bff --inputs <dir of .jsonl.gz> --output-directory <attrs out> \
  --bloom-filter-file conveyor/decon/decon_v2.bff --expected-ngram-count 100000000 --fp-rate 1e-6 \
  --min-ngram-size 13 --max-ngram-size 13 --filtering-threshold 0.8 \
  --no-update-bloom-filter --no-save-bloom-filter --annotate-attribute-only --no-progress
```
Paragraph mode (default). Filter sparsity 0.115. Span offsets in the output are BYTE offsets (README.md says characters; wrong for non-ASCII text). Optional post-filter used in `validate_v2.py` (`span_ok`): ignore a span whose text has < 6 alphabetic tokens or < 8 distinct tokens. `run_slice.sh` is not changed; to switch, replace `decon/decon.bff` with `decon/decon_v2.bff` in step 5.

## Validation (`reports/decon_v2.json`)
**(c) Slice** (`data/slice/s5_gz`, 2655 docs): v1 5 hits (all false positives), **v2 0 hits**.
Harder probe, the whole raw web set (13,353 docs incl. boilerplate pages, no heuristic filtering): v1 73 hit docs, v2 10 (2 after the span post-filter). The remaining ones are partial-paragraph matches of generic content: Lorem ipsum text (tencent_cl_bench_life) and a LaTeX `\begin{pmatrix}0\\1\end{pmatrix}` fragment (math_500); the others are number/ruler/code-idiom spans that the post-filter removes.

**(b) Planting**: 20 items (4 each from gsm8k, mmlu, humaneval, mbpp, swebench_verified; random, seed 20261127, restricted to items that have a >= 13-token paragraph in the v2 reference, see caveat) inserted mid-document into 20 slice docs: **v2 20/20 flagged** (v1 20/20). swebench items: first 3000 chars (issue text). Same items flattened to one line: v2 11/20, v1 0/20 (gsm8k and mmlu 8/8; code and the swebench head policy lose part of the item, so < 0.8 of its n-grams match).

**(a) Self-test** (original item text through the filter; share of items with >= 1 flagged paragraph; "flag." = share of items that have any >= 13-token line at all, the ceiling for paragraph mode). Reflow = the item flattened to one line.

| bench | items | flaggable | v1 | v2 | v1 reflow | v2 reflow |
|---|---|---|---|---|---|---|
| aime_2024 | 30 | 1.00 | 1.00 | 1.00 | 0.33 | 0.93 |
| aime_2025 | 30 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| aime_2026 | 30 | 1.00 | 1.00 | 1.00 | 0.70 | 0.97 |
| arc_challenge | 1471 | 0.80 | 0.80 | 0.80 | 0.00 | 0.80 |
| arc_easy | 2946 | 0.73 | 0.73 | 0.73 | 0.00 | 0.73 |
| bbh | 6511 | 0.91 | 0.91 | 0.87 | 0.22 | 0.87 |
| boolq | 3270 | 1.00 | 1.00 | 1.00 | 0.80 | 1.00 |
| commonsenseqa | 2361 | 0.57 | 0.57 | 0.57 | 0.00 | 0.57 |
| cruxeval | 800 | 0.65 | 0.65 | 0.48 | 0.00 | 0.37 |
| drop | 9535 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 |
| ds1000 | 1000 | 1.00 | 1.00 | 1.00 | 0.00 | 0.75 |
| gpqa_diamond | 198 | 1.00 | 1.00 | 1.00 | 0.18 | 0.95 |
| gsm8k | 1319 | 1.00 | 1.00 | 1.00 | 0.01 | 0.91 |
| hellaswag | 20045 | 0.99 | 0.99 | 0.99 | 0.01 | 0.99 |
| humaneval | 164 | 0.99 | 0.99 | 0.97 | 0.00 | 0.54 |
| humaneval_plus | 164 | 1.00 | 1.00 | 0.93 | 0.89 | 0.00 |
| ifeval | 541 | 0.99 | 0.99 | 0.97 | 0.84 | 0.96 |
| math_500 | 500 | 1.00 | 1.00 | 1.00 | 0.49 | 0.86 |
| math_full | 10000 | 1.00 | 1.00 | 1.00 | 0.53 | 0.88 |
| mbpp | 600 | 0.94 | 0.94 | 0.90 | 0.01 | 0.48 |
| mbpp_plus | 378 | 0.95 | 0.95 | 0.93 | 0.02 | 0.48 |
| mmlu | 15858 | 0.85 | 0.85 | 0.85 | 0.05 | 0.85 |
| mmlu_pro | 12102 | 0.92 | 0.92 | 0.92 | 0.01 | 0.91 |
| multipl_e | 12667 | 0.99 | 0.99 | 0.97 | 0.02 | 0.57 |
| nq_open | 3610 | 0.06 | 0.06 | 0.06 | 0.00 | 0.06 |
| openbookqa | 1000 | 0.31 | 0.31 | 0.31 | 0.00 | 0.31 |
| piqa | 4922 | 0.61 | 0.61 | 0.61 | 0.07 | 0.61 |
| siqa | 1954 | 0.77 | 0.77 | 0.77 | 0.00 | 0.77 |
| squad | 10570 | 1.00 | 1.00 | 1.00 | 0.94 | 1.00 |
| squad_v2 | 11873 | 1.00 | 1.00 | 1.00 | 0.97 | 1.00 |
| swebench_verified | 500 | 1.00 | 1.00 | 0.97 | 0.00 | 0.00 |
| triviaqa | 17944 | 0.63 | 0.63 | 0.63 | 0.02 | 0.63 |
| winogrande | 3034 | 1.00 | 1.00 | 1.00 | 0.02 | 1.00 |

27/33 proxy benches reach >= 70% in original layout (v1 also 27). The 6 below are structural, not regressions: nq_open 0.06, openbookqa 0.31, commonsenseqa 0.57, piqa 0.61, triviaqa 0.63 (items made of short lines, so bff, which ignores lines < 13 tokens, cannot flag them in any layout that keeps the lines), cruxeval 0.49 (v1 0.65; the loss is R6/R7 removing tiny code lines). Flattened to running text, v2 reaches >= 70% on 21/33 vs 8/33 for v1. Registry benches are in the JSON; head-policy benches intentionally drop (tracelite 0.79 -> 0.03 of items, extractbench 1.0 -> 0.01, zclawbench 1.0 -> 0.00 on the raw JSON layout since the reference stores the decoded user message).

## Caveats
- Short-answer / short-line benchmarks (NQ-open, OpenBookQA, PIQA, TriviaQA, CSQA, Winogrande answers) are weakly covered by paragraph-mode bff regardless of version; use the reflow paragraph (v2) and expect detection only when the item appears as one >= 13-token line.
- Field identification is heuristic (no columns). Items of `head` benches lose answers/solutions/patches on purpose; a document that contains only a SWE-bench patch or a terminal-bench solution script will not be flagged.
- R4 had little effect on this web set (13k docs); rule parameters (50% / 2 docs) were not tuned.
- Lorem ipsum from tencent_cl_bench_life is still in the reference (one paragraph); drop it if it ever fires.
