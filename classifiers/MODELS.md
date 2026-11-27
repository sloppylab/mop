# conveyor classifiers (fastText, CPU-trained on the Mac, Nov 2026)
Venv: `.venv` (fasttext-wheel, pyarrow, scipy, sklearn); run `.venv/bin/python -I <script>`. Scripts: `train_edu.py`, `train_aigen.py` (`prep_raid_stream.py` = abandoned RAID sampler, unused). Raw downloads deleted; scripts need the data re-downloaded into `raw/` to rerun.
Metrics: `../reports/classifiers.json` (full), `classifiers_edu.json`, `classifiers_aigen.json`.

**Preprocessing contract.** datamap-rs `fasttext_annotator` does only `text.replace("\n"," ")`, truncates to `max_text_length` bytes, appends "\n". Models were trained on exactly that (no lowercasing), first 5000 chars. Always set `max_text_length: 5000`.

## A. Edu quality
Source: HuggingFaceFW/fineweb-edu-llama3-annotations @ 72df4c92fb1b48beceb16016e8f695ec40a6c3a5, ODC-BY (text from FineWeb, Llama-3-70B scores 0-5). **Only 2 of 8 shards downloaded (slow network): 116,856 docs**; split by md5(url): 105,135 train / 11,721 test.
Hyperparams: dim 96, wordNgrams 2, epoch 5, lr 0.1, minCount 3, bucket 2M, softmax, no subwords.
- `models/edu_fasttext.bin` labels `__label__0 ... __label__5` (6-class). Expected score = sum(p_i * i).
- `models/edu_binary_fasttext.bin` labels `__label__edu` (score>=3) / `__label__notedu`.
Held-out results (n=11,721; score dist 0:1467 1:6603 2:2591 3:854 4:206 5:0 -- no 5s in this subset):
- 6-class accuracy 0.644, macro-F1 0.385 (over 5 present classes lower than 6-class avg), per-class F1: 0:.47 1:.78 2:.43 3:.24 4:.00.
- Spearman(expected score, int score) = 0.677. Binary model: Spearman(P(edu), score) = 0.639.
- Binary >=3: at threshold 0.5 P=0.74 R=0.35 F1=0.48; best-F1 threshold 0.3 -> F1 0.57. (6-class P(>=3)>0.5: F1 0.35.)
- Published FineWeb-Edu classifier (Snowflake-arctic-embed-m + regression head, 46,867 holdout): accuracy 0.71, macro-F1 0.50, binary F1 0.82 at threshold 3 (their model card). Ours is clearly weaker (as expected: bag of n-grams, 1/4 the data, hold-out not identical); use it only as a cheap pre-filter/ensemble member. For a hard filter use a low P(edu) threshold (~0.3) or rank by expected score.
datamap config:
```yaml
- name: fasttext_annotator
  kwargs: {fast_text_file: classifiers/models/edu_binary_fasttext.bin, output_field: metadata.edu, k: 2, max_text_length: 5000}
- name: float_filter
  kwargs: {float_field: metadata.edu.__label__edu, lower_bound: 0.3}
```
(Check the datamap output shape; per docs the output is a dict label->prob, as with `metadata.language.__label__en`. Use k:6 and `__label__0..5` for the 6-class model.)

## B. AI-generated / machine text (`models/aigen_fasttext.bin`)
Labels `__label__human`, `__label__machine`. Source: **MAGE only** (yaful/MAGE @ 342663f0a2b775455c023f5d36a1341ff0ec5402; HF card says Apache-2.0, GitHub README says CC BY 4.0; underlying human text comes from Reddit/CMV/ELI5/XSum/WritingPrompts etc. with their own terms -- treat as research-use; check before redistributing the model). Candidates checked: RAID (MIT, 11.8 GB train.csv, sorted by attack then domain; my range-sampling attempt got no human rows and was abandoned), HC3 (CC-BY-SA-4.0, not used), M4/M4GT (repo not found/gated). Generators in MAGE are 2022-23 era only (OPT, LLaMA-1, GLM-130B, BLOOM, FLAN-T5, T0, GPT-J/NeoX, GPT-3.5/davinci) -- **no modern LLMs**.
Data: MAGE's own train/valid/test splits, per-domain balanced human:machine (machine stratified across generators): 84,302 train (42,151 per class), 33,267 val, 24,045 test. Domains: cmv, eli5, roct, tldr, wp, xsum (hswag/squad/yelp human-only domains dropped; **leak: "sci_gen" human-only domain slipped through the filter, ~188 test docs; minor but real**).
Held out entirely from train/val: LLaMA family (7B/13B/30B/65B): 6,793 machine docs + same number of human test docs. Mistral was planned but needs RAID (not obtained). Also MAGE `test_ood_set_gpt` (unseen domains + unseen GPT model, 1,562 docs).
Hyperparams (best val acc 0.814 of 4 configs): dim 64, wordNgrams 2, epoch 10, lr 0.1, minCount 3, bucket 2M. (Reported numbers are for the saved model, picked by val.)
Results at P(machine)>0.5:
| set | acc | machine recall | human FPR | AUROC |
|---|---|---|---|---|
| test, seen generators | 0.821 | 0.688 | 0.086 | 0.867 |
| held-out LLaMA family | 0.720 | 0.527 | 0.087 | 0.801 |
| MAGE OOD (new domains+GPT) | 0.711 | 0.608 | 0.181 | 0.807 |
Per-family recall (test): eleuther 0.86, opt 0.78, openai(GPT-3.5/davinci) 0.76, T5/T0 0.50. By domain acc 0.71-0.90.
**False positives on clearly human pre-2020 text** (C4 en, crawl 2019, 20,000 docs >=50 words, partial shard): P(machine)>0.5 flags **24.6%**, >0.9 flags 8.5%, >0.99 flags 2.5%. At the threshold giving 1% human FPR on MAGE test (0.984), machine recall is only 26% (20% on LLaMA). Verdict: **weak; do not use as a hard filter.** Only usable as a soft feature with threshold >=0.99 (and expect it mostly flags forum/short informal style, since it was trained mainly on Reddit/news-style MAGE domains). It is untested on any modern (GPT-4/Claude/Llama-3+) output and almost certainly worse there. A real implicit-duplication filter needs newer generators + web-domain data (RAID-train non-adversarial, or generate our own with Qwen), plus near-dup/perplexity features.
datamap config:
```yaml
- name: fasttext_annotator
  kwargs: {fast_text_file: classifiers/models/aigen_fasttext.bin, output_field: metadata.aigen, k: 2, max_text_length: 5000}
- name: float_filter
  kwargs: {float_field: metadata.aigen.__label__machine, upper_bound: 0.99}
```

## C. DCLM fastText (second opinion) -- NOT downloaded
Network too slow for 2.4 GB. mlfoundations/fasttext-oh-eli5 @ cd8b714a90f2dbcd3b02cf5fc972e5d7c7f4f107, MIT, file `openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train.bin` (2,387,190,433 bytes), labels `__label__hq` / `__label__cc`; fetch to `models/dclm_oh_eli5.bin` when bandwidth allows, config same as above with `__label__hq`.

## Notes
Model files are large (~0.9 GB edu x2, 0.55 GB aigen) because of 2M buckets; `m.quantize()` (-> .ftz) would shrink them but was not evaluated.
