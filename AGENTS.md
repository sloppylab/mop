# mop: rules for agents

Pretraining data pipeline in Rust (Dolma in, tokenized shards out); see `README.md` and `PIPELINE.md`.
Repo `sloppylab/mop` (public), branch `main`. Rules for code changes: `docs/rules/rust.md`.

## Layout
- `crates/<name>/`: one Cargo package per stage, no root workspace. `vendor/`: vendored third-party clones (git-ignored, read-only).
- `data/`, `bin/`, model and work dirs: local, git-ignored.

## Verify
Check (fmt, clippy with warnings denied) and test run per crate; the exact commands are `commands.check` and `commands.test` in `.rat/rat.toml`, and CI runs the same.

## Commits and PRs
**No AI attribution in commits or PRs**: no `Co-Authored-By` for any model or tool, no "Generated with ..." lines. Never commit data, models, secrets, local paths or hostnames.

## Source precedence
When sources disagree, the newest owner comment wins, then a recorded decision, then the issue body, then docs, then older agent comments. Report the conflict in the issue or PR instead of silently choosing.
