# Rules

- Each crate under `crates/` is its own Cargo package; run cargo with `--manifest-path crates/<name>/Cargo.toml`.
- Data, models, vendored clones (`vendor/*/`) and build tools (`crates/*/.tools/`) are git-ignored and local. Never commit
  them, never edit vendored code; patches go in `vendor/patches/`.
- Keep the Dolma format as the contract between stages: a change to a crate's output needs a test with a hand-written expectation.
- `cargo fmt` and `cargo clippy -D warnings` must be clean before a push.
- A change touches one crate unless the issue says otherwise.
- Never commit secrets, local paths, hostnames or private URLs: this repo is public.
