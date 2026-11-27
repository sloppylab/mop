# conveyor classifiers v2 (trained on LLM labels, Nov 27 2026)
Full numbers: `../../reports/classifiers_v2.json`. Rebuild everything: `./run_all.sh` (venv `.venv`, python 3.14; ~10 min). Scripts: `build_data.py` (join labels+texts, domain split), `train_ft.py`, `embed.py`, `train_emb.py`, `eval_extra.py`.

## Labels and split
- Source: OpenCode Go `deepseek-v4.1-flash` (FineWeb-Edu rubric text + llm_likelihood + is_boilerplate), Dolma attributes in `label/out/attributes/slice_en_all` (English) and `slice_raw_all` (multilingual, **partial: only 1,626 docs of ~13k were done when this ran**). 3,975 labelled docs in total (overlap between the two runs deduped by id), of which ~30% are non-English. Plus 80 `gen_pilot` machine texts (4 modern models) as llm_likely=1 positives. Labels are one LLM's opinion, with its own errors; nobody has audited them yet. Provenance (model, licence/ToS of outputs) is still the open question from `label/README.md`.
- Split: md5(URL domain: last two host labels) % 5 == 0 -> test. No domain overlap. gen_pilot docs inherit the domain of the real doc they imitate.
- Sizes (train / test docs): all 3,304 / 751. edu and boilerplate 3,240 / 735; llm_likely (>=4 vs <=2, level 3 dropped) 2,762 (64 are gen) / 600 real + 16 gen.
- Held-out base rates: edu>=3 5.3% (39 docs), edu>=2 24%, llm_likely 39.5%, boilerplate 35%. Held-out language: 520 en / 215 other.
- Targets: edu = 0-5 (fastText 6-class expected score; ridge on embeddings) and binary >=3; llm_likely; boilerplate.

## Models (`models/`)
| file | what | size |
|---|---|---|
| `ft_edu6.{bin,ftz}`, `ft_edu3`, `ft_llm`, `ft_boil` | fastText supervised, dim 50, 200k buckets, 25 epochs, lr 0.2 (word-ngrams 1-2; boil uses char 2-4grams), picked on an inner domain-split | .bin 55 MB, **.ftz 3.8 MB** |
| `emb_head_{edu6,edu3,llm,boil}.{pkl,npz}` | ridge (edu6) / logistic (others) on 384-d e5 embedding; `.npz` has `w`,`b` for a Rust dot product | 3 KB |
| `emb/e5s/` (not a trained model) | multilingual-e5-small int8 ONNX (118 MB) + tokenizer.json. MIT licence (intfloat card). Xenova ONNX conversion, same weights. | 135 MB |
fastText labels: edu6 `__label__0..5`; edu3 `__label__edu/notedu`; llm `__label__llm/human`; boil `__label__boil/clean`.

## Held-out results (same test ids; 95% bootstrap CI on AUROC is about +-0.03 for llm/boil and +-0.05 for edu>=3)
| target | metric | fastText .bin | fastText .ftz | e5-small + head | v1 (public labels) |
|---|---|---|---|---|---|
| edu (0-5) | Spearman | 0.551 | 0.505 | **0.642** | 0.601 (edu6 expected), 0.568 (binary) |
| edu>=3 (39 pos) | AUROC / best F1 | 0.80 / 0.33 | 0.80 / 0.34 | **0.87 / 0.40** | 0.85-0.86 / 0.40-0.46 (n=483, 33 pos) |
| edu>=2 (174 pos) | AUROC / F1 | 0.81 / 0.59 | 0.79 / 0.58 | **0.86 / 0.66** | n/a |
| llm_likely | AUROC | 0.899 | 0.893 | **0.919** | **0.510** (aigen) |
| llm_likely | best F1 | 0.796 | 0.796 | **0.816** | 0.65 (= flag-everything) |
| llm_likely | precision at recall 0.5 | 0.944 | 0.945 | 0.955 | 0.495 (= base rate) |
| llm_likely | recall of the 16 held-out gen docs at best-F1 thr | 0.875 | 0.875 | 0.938 | n/a |
| boilerplate | AUROC / F1 | 0.896 / 0.78 | 0.892 / 0.77 | **0.936 / 0.82** | none |
v1 comparison uses the 483 / 392 held-out docs that went through the slice pipeline (English only). On edu, v1 (trained on 117k FineWeb-Edu labels) is about as good as our v2 fastText and slightly worse than the embedding; the CIs overlap. **The clear win is llm_likely**: v1 aigen is at chance, v2 gets 0.90-0.92 AUROC. English vs non-English AUROC (ftz / emb): llm 0.93 / 0.92 en, 0.80 / 0.89 other; boil 0.91 / 0.92 en, 0.81 / 0.94 other. The embedding transfers across languages much better; fastText ngrams are weaker outside English (the non-English edu>=3 set has 6 positives, so ignore it).
Quantization: .ftz is 14x smaller; llm and boil lose 0.004-0.006 AUROC. edu6 expected-score Spearman drops 0.551 -> 0.505, so for edu ranking keep the .bin or use the embedding; edu3 .ftz is unchanged.

## Learning curve (train on 25 / 50 / 100% of train, 3 seeds for subsets; held-out Spearman for edu, AUROC for the rest)
| target | fastText | embedding |
|---|---|---|
| edu (Spearman) | 0.33 / 0.49 / 0.55 | 0.60 / 0.63 / 0.64 |
| edu>=3 | 0.57 / 0.72 / 0.80 | 0.83 / 0.85 / 0.87 |
| llm_likely | 0.845 / 0.879 / 0.899 | 0.907 / 0.913 / 0.919 |
| boilerplate | 0.843 / 0.887 / 0.897 | 0.924 / 0.929 / 0.936 |
Reading: fastText has not saturated (+0.02 to +0.07 per doubling), so more labels help it. The embedding head is data-efficient and gains about +0.005 to +0.02 per doubling, i.e. 4x the labels (~16k) would add perhaps +0.02 AUROC for llm/boil, and edu>=3 would gain most (still rising, and it has only ~170 positives in train). Labelling 50k more is justified mainly for (a) a fastText that can match the embedding on all languages, (b) edu>=3 positives, (c) fine-tuning instead of a linear head. It is not needed to get a usable llm_likely/boilerplate gate from the embedding. A cheaper step first: finish the 13k multilingual run (already running) and rerun `run_all.sh`.

## Honest limits
- Small data: 751 test docs, 39 edu>=3 positives. Single split, no repeated CV; metrics have the CIs noted above, and the edu>=3 F1 values (0.3-0.45) are very noisy. Hyperparameters were picked on an inner split of train, but the architecture choices (e5 vs fastText) were looked at on test, so slight optimism.
- Labels come from one cheap LLM and have not been audited (planned kimi-k3 audit of 300 docs). Pilot agreement with kimi-k3 on edu was Spearman 0.71, so label noise puts a ceiling on edu. The test set contains the same label noise.
- Only a single crawl piece (CC-MAIN-2026-47, one WARC piece): domains and templates are from one 2-hour crawl slice. Expect lower scores on other crawls. Domain split helps but near-duplicate site templates on different domains can still leak.
- llm_likelihood is the labeller's opinion of "looks LLM-written", not ground truth authorship. gen_pilot positives are only 80 docs from 20 titles x 4 models, 16 in test; that recall number means little. The models score "SEO/LLM filler style" more than provenance.
- ftz non-English quality is clearly worse than the embedding.

## Plugging into datamap-rs (tested: the Rust `fasttext` crate loads `.ftz`; 300 docs match Python to <=0.034 max prob difference, from char vs byte truncation of >5000-char docs)
```yaml
- name: fasttext_annotator
  kwargs: {fast_text_file: classifiers/v2/models/ft_llm.ftz, output_field: metadata.llm_v2, k: 2, max_text_length: 5000}
- name: fasttext_annotator
  kwargs: {fast_text_file: classifiers/v2/models/ft_boil.ftz, output_field: metadata.boil_v2, k: 2, max_text_length: 5000}
- name: fasttext_annotator
  kwargs: {fast_text_file: classifiers/v2/models/ft_edu6.bin, output_field: metadata.edu6_v2, k: 6, max_text_length: 5000}
- name: float_filter     # example gate; thresholds below are best-F1 points, not tuned for a target precision
  kwargs: {float_field: metadata.llm_v2.__label__llm, upper_bound: 0.8}
```
Preprocessing is the same as v1 (replace \n by space, first 5000 chars, no lowercasing). Thresholds: pick from the PR curves at the precision you want; for llm use `__label__llm` ~0.4 for balanced F1 and 0.8+ for a low false-positive drop (I did not tabulate this and the held-out set is small).

## Embedding model: where it goes (datamap cannot run it)
Measured on the M5 CPU (10 threads, int8 ONNX, max 512 tokens, batch 16 sorted by length, labeller running at the same time): **24 docs/s (8.7k tokens/s) on the mixed 3.7k-doc run, 45 docs/s (12.7k tok/s) on a later 343-doc run with shorter docs (283 tokens vs 370)**. So ~25-45 docs/s, i.e. 100k docs in about 40-70 min, 1M docs about 8-11 h on this machine. That is 100x slower than fastText (~3k docs/s), so it is a second-stage tagger for already-filtered docs (e.g. after heuristics+dedup), not a first-pass filter. Truncating to 256 tokens would about double the speed; I did not test the accuracy cost.
Options:
1. Quickest: a Python tagger (`embed.py` + `.npz` heads) that reads Dolma docs and writes Dolma attribute files (`attributes.emb_edu`, `emb_llm`, `emb_boil`) beside the docs, joinable by id. Works today.
2. Later: a small Rust crate `embtag` with `ort` (same ONNX file + `tokenizer.json` via the `tokenizers` crate, which is the same code the Python used; heads are a 384-float dot product, weights in `models/emb_head_*.npz`), with a rayon pool of sessions. Port check: the ONNX model has input_ids/attention_mask only, mean-pooling and L2-norm are done outside the graph. `candle` would need the BERT weights in f32 (470 MB, over the download budget used here) and is slower than ort int8 on CPU.
Note that the int8 quantization of the encoder was not compared with fp32 (no download budget); the heads were trained on int8 embeddings, so they are consistent with it.
