# Usage of vendored Ai2 tools (verified 2026-11-26 on Apple M5, 10 cores)

Binaries: `vendor/bin/{datamap-rs,duplodocus,bff}` (copied from each repo's target/release). Rebuild: `cargo build --release` in the repo dir.
Smoke data: `python3 -I vendor/smoke_gen.py` writes `data/smoke/documents/part-00{0..3}.jsonl.zst` (1920 docs: 1400 unique, 200 exact dups,
200 near dups (~2.5% of words replaced), 20 docs with an eval paragraph pair embedded, 105 junk/non-English) and `decon/smoke/eval.jsonl` (30 eval passages).
Helpers: `vendor/tally.py` (count `metadata.kind` per dir), `vendor/dupcheck.py`. Python 3.15 has `compression.zstd`; run with `-I`.
All commands below run from `/Users/rumata/disk/sloppylab/mop`; `B=$PWD/vendor/bin`.

## Working directory trick (datamap)
datamap configs reference `banlists/...` and `ft_classifiers/lid176.bin` relative to the CWD. We run from `vendor/run/`, which holds symlinks
`banlists -> ../datamap-rs/banlists` and `ft_classifiers -> ../models`. Do not edit the repo itself.

## 1. datamap-rs `map` (heuristic filters + fastText LID)
```
cd vendor/run
$B/datamap-rs map --input-dir ../../data/smoke/documents --output-dir ../../data/smoke_out/dclm \
    --config ../datamap-rs/configs/dclm/dclm_config.yaml         # also: --err-dir DIR, --delete-after-read ; global --threads N
```
(flags are `--input-dir`, with dashes; docs/map.md shows underscores and is wrong.)
- Input: any `*.jsonl[.gz|.zst]` flat dir (basenames unique). Output: `OUT/step_NN/<same filename>` = docs REMOVED at step NN, `OUT/step_final/` = survivors.
  Files stay `.jsonl.zst`. Survivors keep ALL input fields (id, text, source, added, created, metadata) plus the annotations written into the doc itself
  (not separate attribute files): dclm adds `metadata.lang` = {`__label__en`: p, ...top-10 labels} and `original_word_count`; all_dressed also adds `metadata.madlad`, `metadata.text_hash` (128-bit) and `id` (add_id).
  Text may be modified by line modifiers (so `text` of survivors can differ from input).
  Stats printed to stdout per step (time share, docs removed).
- Config fields: `text_field`, `pipeline: [{name, kwargs}]`. Field paths are dotted (`metadata.warc_url`).
- GOTCHA: dclm config reads URL from `metadata.warc_url`; all_dressed config reads `metadata.WARC-Target-URI` (the URL filters are then silent no-ops on docs lacking it, no error).
  Our warc2dolma must emit the URL under whichever key the config we choose uses, or we sed the config copy.
- GOTCHA: configs/all_dressed and dclm both hard-code `ft_classifiers/lid176.bin` and `float_filter lower_bound 0.65` on `__label__en` (English-only).
- Smoke result (dclm): 1920 in -> 1812 out. Removed: 80 by LID/English (all 30 non-English + the 50 repeat/symbol junk), 20 by page_len (short), 8 by stop_word. all_dressed: 1812 out too (junk caught by page_len/symbol/stop_word steps instead).
- Throughput (38,400 docs = 20x smoke, ~1 KB-8 KB docs, M5): dclm 9,900 docs/s (3.9 s); all_dressed 5,600 docs/s (6.8 s; madlad sentence rules cost). In dclm, 55% of time is `massive_web_repetition_filter`, 28% fastText LID.
  Note smoke docs are random-word text, real web text will be slower per doc.

### Processors per shipped config and external files they need
- `configs/dclm/dclm_config.yaml`: url_substring_filter x4 (banlists/refinedweb_*), newline_removal_modifier, fasttext_annotator (lid176.bin), float_filter, page_len_filter, word_len_filter, symbol_ratio_filter, bullet_filter,
  ellipsis_line_ratio_filter, alphabetic_word_ratio_filter, stop_word_filter, massive_web_repetition_filter, word_count_adder, ratio_line_modifier x2, regex_line_modifier, line_len_modifier, substring_line_modifier x3, word_removal_ratio_filter.
  Files: banlists (in repo) + `lid176.bin` (131 MB, downloaded, WORKS).
- `configs/all_dressed/all_dressed_config.yaml`: non_null_filter, url_substring_filter x10 (refinedweb + fineweb_url_filters banlists, in repo), page_len_filter x2, word_len/symbol_ratio/bullet/ellipsis/alphabetic/stop_word filters,
  newline_removal_modifier x2, massive_web_repetition_filter, word_count_adder, ratio_line_modifier x2, regex_line_modifier, line_len_modifier, substring_line_modifier x3, word_removal_ratio_filter, fasttext_annotator (lid176.bin), float_filter,
  madlad400_sentence_annotator (lid176.bin + banlists/madlad400_cursed.txt.gz), madlad400_rule_filter, hash_annotator (128-bit text hash), add_id. Files: lid176.bin only. WORKS.
- Other all_dressed configs (NOT run): `alldressed5_qc.yaml` (fasttext_annotator x2 + max_extractor; needs ultrafineweb.bin 2.1 GB and wo_topic.bin 4.2 GB, skipped);
  `mixing_classifiers.yaml` (same shape, dolma3_qc/model.bin + weborganizer/model.bin, no public download script); `fuzzy_suffarr.yaml` (interval_filter); `minhash_groupfilter_config.yaml` (group-filter keyed on `metadata.minhash.cc_id`, i.e. exactly the field duplodocus annotates).
- `configs/code/`: classifiers/<lang>.yaml = one `ultrafineweb_annotator` (fastText per language, output `metadata.code_quality`), filters/python.yaml = `text_len_filter` + `float_filter` on `metadata.code_quality.__label__pos`.
  Models are only on `s3://ai2-llm/classifiers/code-quality/trained_models/fasttext/...` (paths hard-coded to /mnt/raid0/...). NOT run. Other subcommands of datamap-rs: reshard, reservoir-sample, percentile-finder, discrete-partition, range-partition, group, group-filter, shuffle, count.

## 2. duplodocus (no `dedup-tool` dir: the repo root IS the crate; README's `cd dedup-tool` is stale)
Built with `cargo build --release` in vendor/duplodocus (1 harmless warning: dependency `src = "0.0.6"` has no lib target).
Exact (annotate mode, keeps every doc):
```
$B/duplodocus exact-dedup-memory --input-dir data/smoke/documents --output-dir data/smoke_out/exact_ann --annotate-key metadata.exact_dup
```
  -> each doc gets `metadata.exact_dup = {"hash": "<128-bit decimal>", "num_dups": N}`; duplicated iff num_dups > 1 (NOTE: all copies incl. the first are marked, so "which to drop" needs a keep-first rule downstream).
  Without `--annotate-key` it removes duplicates (keeps first): 1920 -> 1674. Verified: all 200 exact dups + their 200 originals had num_dups>1; 0 false flags on unique docs w/o dup. (Whole-text hash, so 20 identical "junk_symbols"-type docs also collapse.)
  Output keeps `.jsonl.zst`, same filenames.
MinHash (annotate mode):
```
$B/duplodocus minhash-memory --input-dir data/smoke/documents --storage-dir data/smoke_out/mh_work --output-dir data/smoke_out/mh_ann \
   --tokenizer cl100k --annotate true --annotate-key metadata.minhash --remove-duplicates false --num-buckets 26 --bucket-size 11 [--cleanup-storage]
```
  -> docs in a duplicate cluster get `metadata.minhash = {"cc_id": u64, "cc_idx": i, "cc_size": n}` (clusters of size 1 get no annotation). Keep rule: cc_idx == 0 (one survivor per cluster).
  Verified: 198 of 200 near dups are in a cluster (size>=2) with their source doc; the 2 misses are above the Jaccard cut for 26x11 (stricter than the 20x5 README default, which gives higher recall). 463 of 1920 docs would be removed (cc_idx>0).
  `--remove-duplicates true` instead drops all but one per cluster: 1920 -> 1456.
- GOTCHA (bug): do NOT omit `--tokenizer`. The built-in default `cl100k_base` is rejected by the code's own tokenizer parser ("Unknown tokenizer: 'cl100k_base'", panic in minhash_base.rs:403). Pass `--tokenizer cl100k` (or `uniseg`/`p50k`/`bytes`), also in YAML configs. No patch made, flag is enough.
- GOTCHA: `--storage-dir` must be on local disk, is reused as scratch; delete or use `--cleanup-storage` between runs. Input basenames must be unique.
- Throughput (38,400 docs): exact 248,000 docs/s (0.15 s; in-memory); minhash 9,300 docs/s (4.1 s). Disk/distributed variants (`exact-dedup-disk-*`, `mh-*`) not exercised.

## 3. bff (revbucket fork) as decontamination checker
- Reads only `*.json*.gz` (GZIP) inputs under a directory (glob `**/*.json*.gz`), writes gz. No zstd support: convert once (`zstd -dc x.jsonl.zst | gzip -1 > x.jsonl.gz`); smoke copies in `data/smoke_gz/documents`, eval in `decon/smoke_gz/eval.jsonl.gz`.
- Step 1, build + save a filter from the eval set (writes `eval.bff`, size set by expected-ngram-count & fp-rate; 2.4 MB here):
```
$B/bff bff --inputs decon/smoke_gz --output-directory data/smoke_out/bff_filter/out --bloom-filter-file data/smoke_out/bff_filter/eval.bff \
   --expected-ngram-count 1000000 --fp-rate 0.0001 --min-ngram-size 13 --max-ngram-size 13 --remove-type document --annotate-attribute-only --no-progress
```
- Step 2, read-only check over documents:
```
$B/bff bff --inputs data/smoke_gz/documents --output-directory data/smoke_out/bff_decon --bloom-filter-file data/smoke_out/bff_filter/eval.bff \
   --expected-ngram-count 1000000 --fp-rate 0.0001 --min-ngram-size 13 --max-ngram-size 13 --no-update-bloom-filter --no-save-bloom-filter --annotate-attribute-only --no-progress
```
  Must pass the same ngram-count/fp-rate/ngram sizes in both steps (the filter file has no header). With `--annotate-attribute-only`, each output line is
  `{id, source, text, bff_duplicate_spans: [[start,end],...] (character offsets into text), bff_contained_ngram_count}`. NOTE: despite the name it still emits `text` (not a slim attribute file; metadata is dropped), join by `id`.
  A doc is contaminated iff `bff_duplicate_spans` is non-empty. Verified: 20/20 embedded eval passages flagged, 0 of 1,900 others (incl. 400 dups) flagged.
  Tune: `--filtering-threshold` (default 0.8 = fraction of ngrams present to count as a hit), n-gram 13 words is the Dolma decon default; use smaller ngram sizes for short eval items (min-ngram-size = shortest passage handled). Paragraph mode (default) splits on `\n`.
- Throughput: 28,000 docs/s on 38,400 docs (1.4 s).
- Size the filter to total eval ngrams: expected-ngram-count 1e9 at fp 1e-4 needs ~2.4 GB RAM-resident; the 1e6 smoke filter is 2.4 MB.
- allenai/bff (original, 2023) was cloned but not built.

## General gotchas
- Network at build time only (crates.io). First build of all three took ~9 min wall (parallel), target dirs 1.5 GB.
- No cmake/brew needed: fasttext crate compiled with the system C++ toolchain. (I started `brew install cmake` and killed it once it proved unnecessary; if /opt/homebrew has a partial cmake artifact, ignore.)
- datamap output naming: survivors in `step_final/`, rejects scattered by step; for a tag-don't-delete manifest (our plan) use annotators only and avoid filter steps, or keep the step_* dirs as the reject log.
- duplodocus and datamap annotate inside the doc JSON (metadata.*), not in Dolma `attributes/<tagger>/` files; our glue must split these out if we want the parallel-attributes layout.
