# conveyor — pretraining data pipeline (slice scale)
Plan: DS_SCALE_PLAN.md (§4 stages, §5 reuse table). Rule: reuse maintained OSS Rust tools; write only glue.
Format: Dolma — documents/*.jsonl.zst {id,text,source,added,created,metadata} + attributes/<tagger>/*.jsonl.zst.
Layout:
- vendor/   cloned upstream tools (datamap-rs, duplodocus, bff), pinned SHAs in vendor/VERSIONS.md
- crates/   our glue crates (warc2dolma, tokshard)
- data/raw  downloaded Common Crawl files (untrusted input)
- data/dolma pipeline outputs
- decon/    eval sets for decontamination (Dolma format)
- configs/  datamap / duplodocus configs
- reports/  per-stage stats
Disk budget on this Mac: keep total under ~25 GB (51 GB free at start). CPU only; never touch ryzen.
