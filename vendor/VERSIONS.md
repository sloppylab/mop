# Vendored tools (shallow clones, depth 1; fetched 2026-11-26)

| dir | repo | commit SHA | commit date | license | built binary |
|---|---|---|---|---|---|
| datamap-rs | https://github.com/allenai/datamap-rs | 506e387c3fe26f677b062d29490d27376d3255ad | 2026-03-18 | Apache-2.0 | `bin/datamap-rs` |
| duplodocus | https://github.com/allenai/duplodocus | 02cf2f74334d4d87cdec8bec24238cc8fdbc3d95 | 2026-03-16 | Apache-2.0 | `bin/duplodocus` |
| bff-revbucket (USED) | https://github.com/revbucket/bff | 7e686d4498a26b32f986a2e706e699d51e485f40 | 2024-04-15 | Apache-2.0 | `bin/bff` |
| bff (allenai, cloned, NOT built) | https://github.com/allenai/bff | c89bb5e66faa56bde190c54c97c407ef07ecc03c | 2023-09-26 | Apache-2.0 | - |

Why revbucket/bff over allenai/bff: same Apache-2.0 license (both LICENSE files are Apache-2.0), the fork is a functional
superset (its README says "originally written by Dirk @ AI2, updated by me"). It has
bloom-filter save/load (`--bloom-filter-file`), `--no-update-bloom-filter` read-only mode, paragraph/document/both removal,
`--whole-paragraphs`, a `sysreq` subcommand, S3 mode, and indicatif progress. allenai/bff is 529 lines vs 1212, last
pushed 2024-04-17; the fork was pushed 2025-05-08. Neither is actively maintained (no 2026 commits), so we pin the SHA.

Patches: none needed (vendor/patches/ is empty). Everything built unmodified on macOS arm64 with cargo 1.99, no cmake.

Rust deps are downloaded from crates.io at build time (normal cargo); no build.rs in any of the three repos.
Binaries were built with plain `cargo build --release` inside each repo dir; `target/` dirs are about 1.5 GB total (deletable).

## Model files (vendor/models/)
| file | size | URL | used by |
|---|---|---|---|
| lid176.bin | 131,266,198 B (125 MiB) | https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin | dclm + all_dressed (fasttext_annotator, madlad400_sentence_annotator) |

Skipped (> 2 GB, per instructions): `ultra_fineweb_en.bin` (2,090,765,888 B, openbmb/Ultra-FineWeb-classifier on HF) and
`allenai/dolma3-fasttext-weborganizer-topic-classifier/model.bin` (4,200,746,022 B). Code-quality classifiers are only on
`s3://ai2-llm/classifiers/code-quality/...` (not fetched). Dolma3 quality classifier (`ft_classifiers/dolma3_qc/model.bin`) and
weborganizer are referenced by mixing_classifiers.yaml but there is no download script for them in the repo.
