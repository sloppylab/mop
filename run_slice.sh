#!/usr/bin/env bash
# End-to-end slice run (CPU only). Reproduces reports/SLICE_REPORT.md numbers.
# Usage: ./run_slice.sh path/to/file.warc.gz   (from the conveyor/ dir)
set -euo pipefail
cd "$(dirname "$0")"
WARC=${1:?warc.gz}; B=$PWD/vendor/bin; S=$PWD/data/slice; R=$PWD/reports/slice
TOK=$PWD/vendor/tokenizers/deepseek_v3_tokenizer.json
rm -rf "$S"; mkdir -p "$S" "$R"
# 0 extract: WARC -> Dolma (resiliparse/fastwarc)
bin/warc2dolma "$WARC" -o "$S/s0_raw" -s "$R"
# 1 heuristics: Ai2 DCLM config + bot-wall banlist (URL banlists, LID en>=0.65, Gopher/C4 rules)
(cd vendor/run && $B/datamap-rs map --input-dir "$S/s0_raw" --output-dir "$S/s1_heur" --config ../../configs/dclm_plus.yaml) > "$R/s1.log"
# 2-3 dedup (annotate only; selection decides)
$B/duplodocus exact-dedup-memory --input-dir "$S/s1_heur/step_final" --output-dir "$S/s2_exact" --annotate-key metadata.exact_dup > "$R/s2.log"
$B/duplodocus minhash-memory --input-dir "$S/s2_exact" --storage-dir "$S/mh_work" --output-dir "$S/s3_mh" --tokenizer cl100k \
  --annotate true --annotate-key metadata.minhash --remove-duplicates false --num-buckets 20 --bucket-size 5 --cleanup-storage > "$R/s3.log"
# 4 fastText classifiers (tag only)
(cd vendor/run && $B/datamap-rs map --input-dir "$S/s3_mh" --output-dir "$S/s4_cls" --config ../../configs/classify.yaml) > "$R/s4.log"
# 5 decontamination (bff read-only against decon/decon_v2.bff)
mkdir -p "$S/s5_gz"; for f in "$S"/s4_cls/step_final/*.jsonl.zst; do zstd -dc "$f" | gzip -1 > "$S/s5_gz/$(basename "$f" .zst).gz"; done
$B/bff bff --inputs "$S/s5_gz" --output-directory "$S/s5_decon" --bloom-filter-file decon/decon_v2.bff --expected-ngram-count 100000000 \
  --fp-rate 1e-6 --min-ngram-size 13 --max-ngram-size 13 --filtering-threshold 0.8 --no-update-bloom-filter --no-save-bloom-filter \
  --annotate-attribute-only --no-progress > "$R/s5.log"
# 6 selection + 7 tokenized shards
python3 -I scripts/select.py "$S/s4_cls/step_final" "$S/s6_all/documents" --decon "$S/s5_decon" > "$R/s6_all.json"
bin/tokshard encode "$S/s6_all/documents" --tokenizer "$TOK" --out "$S/tok_all" --compress
bin/tokshard verify "$S/tok_all"
# optional 8: LLM labels via OpenCode Go (costs allowance): ../tattle/label.py --run <name> --model deepseek-v4.1-flash --input "$S/s4_cls/step_final/*.jsonl.zst" --workers 4 --cap 1
