<a href="https://github.com/sloppylab"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/sloppylab/.github/main/brand/logo-dark.png"><img align="right" alt="Sloppy Lab" src="https://raw.githubusercontent.com/sloppylab/.github/main/brand/logo.png" width="96"></picture></a>

# mop

Pretraining data pipeline in Rust. Mops the internet's slop into clean, reproducible, fully open training data.
Dolma format in, tokenized shards out. Reuses maintained OSS Rust tools; we write only the glue.

| crate | job |
|---|---|
| `broom` | WARC → Dolma documents (extraction) |
| `sniff` | quality / AI-generated-text classifiers → attributes |
| `twins` | deduplication (around duplodocus, bff) |
| `cleanroom` | benchmark decontamination |
| `shredder` | tokenize + shard for training |
| `squint` | TUI to browse docs, scores and why a doc was dropped |

Crates publish as `slop-<name>` on crates.io.

---
Part of [Sloppy Lab](https://github.com/sloppylab) · *The lab is sloppy. The data is not.* · Status: empty, work starts soon.
