# tokshard

Glue crate: Dolma `documents/*.jsonl.zst` -> training token shards (+ per-doc index + manifest), with optional
zstd-seekable compression, verification and random-access reading. Rust lib + `tokshard` binary.
Part of `conveyor/` (see `../../README.md`, `../../DS_SCALE_PLAN.md` §3/§5). CPU only.

## Build / test
```
export CARGO_TARGET_DIR=/some/dir          # optional, keeps target/ out of the repo
cargo build --release                      # binary: $CARGO_TARGET_DIR/release/tokshard
cargo build --release --features bpe-rs    # + `--encoder bpe` (rust-gems bpe core)
cargo test [--features bpe-rs]             # tests need ../../vendor/tokenizers/{gpt2,deepseek_v3}_tokenizer.json
```

## Commands
```
tokshard encode DIR_OR_FILES... --tokenizer tokenizer.json --out OUT
      [--shard-tokens 256000000] [--eos-id N | --eos-token STR | --no-eos] [--keep-ids ids.txt]
      [--threads N] [--dtype auto|u16|u32] [--encoder tokenizers|bpe]
      [--compress [--frame-tokens 65536] [--zstd-level 3]] [--max-docs N]
tokshard verify OUT [--sample 200] [--input DOLMA...] [--tokenizer tok.json]   # exit 1 on any failure
tokshard cat OUT --shard 0 --start 100 --len 64 [--text | --raw]               # random-access read, .npy or .tok.zst
tokshard bench-read OUT --shard 0 --reads 20000 --len 4096                     # random-read benchmark
```
Inputs: files or directories (recursive, sorted) of `*.jsonl.zst` / `*.jsonl`; each line `{id, text, source?, ...}`.
EOS: default = first of `<|endoftext|>`, `<｜end▁of▁sentence｜>`, `<|end_of_text|>`, `</s>`, `<|im_end|>` found in the tokenizer; one EOS id is appended to every doc.
Note: literal special-token strings inside document text (e.g. the text `<|endoftext|>`) are encoded as the special id by the `tokenizers` encoder (round-trips fine, but pollutes the stream; filter upstream if undesired).

## Output format (`OUT/`)
| file | content |
|---|---|
| `shard_00000.npy` | numpy v1.0 `.npy`, 1-D, little-endian `<u2` (vocab <= 65536) or `<u4`; fixed 128-byte header (shape patched on close). `numpy.load(f, mmap_mode='r')` works. |
| `shard_00000.tok.zst` | (with `--compress`) zstd **seekable format** (zeekstd; frames of `--frame-tokens` tokens, last frame shorter); payload = the same raw LE token bytes **without** npy header; dtype comes from manifest. Standard seekable-zstd tools can read it. |
| `shard_00000.idx.jsonl` | one line per doc: `{"id","offset","length","source","bytes"}`; offset/length in tokens within the shard (length includes EOS); `bytes` = UTF-8 bytes of original text. |
| `manifest.json` | `format_version, tokenizer_file (absolute), tokenizer_sha256, vocab_size, dtype, eos_id, encoder, shard_target_tokens, compressed, frame_tokens, zstd_level, total_tokens, total_docs, total_text_bytes, per_source{tokens,docs,text_bytes}, inputs[], shards[{name, idx, n_tokens, n_docs, sha256 (file as stored), raw_sha256 (token bytes), idx_sha256, file_bytes, compressed}]` |

Shards are cut on a document boundary as soon as `n_tokens >= --shard-tokens` (so a shard is slightly larger than the target; docs never span shards).
**Determinism**: batches are tokenized with an order-preserving rayon `par_iter` and appended sequentially; output bytes (and hashes, incl. compressed shards) are identical for any `--threads` (tested: 1/3/8). `raw_sha256` is identical between plain and compressed output of the same input.
dtype auto: `uint16` iff `get_vocab_size(with_added) <= 65536` (GPT-2: 50257 -> uint16; DeepSeek-V3: 128815 -> uint32); writer errors if an id does not fit.

## Verify
`tokshard verify OUT` : tokenizer sha256, per-shard file sha256, idx sha256, raw payload sha256 (decompresses `.zst`), n_tokens, idx offsets contiguous + totals == manifest, then a deterministic evenly-spaced sample of docs (default 200) is read back from the shards, EOS checked, decoded with the tokenizer and compared **byte-exact** to the original text found by scanning the original inputs (paths from manifest or `--input`). Reports mismatches. Tested to catch a flipped byte.
numpy check (10 lines): `scripts/check_npy.py OUT` (run `python3 -I scripts/check_npy.py OUT`; needs numpy, which the system python3 here lacks: I used a venv at `/private/tmp/claude-501/venv/bin/python -I`).
Test input generator: `scripts/make_dolma.py OUT MAX_BYTES [DOCS_PER_FILE]` (real local text: Rust crates in ~/.cargo, Python stdlib, markdown, plus unicode/emoji/CRLF/special-literal edge docs).
Smoke data in `../../data/smoke_tok/`: `documents/` (288 docs, 3 MB) and outputs `out_gpt2` (uint16), `out_ds_u32`, `out_ds_zst` (compressed, 4096-token frames).

## Library
`tokshard::encode::{encode, EncodeConfig}`, `tokshard::shard::ShardReader::open(path, dtype_hint)` -> `read_range(start, len) -> Vec<u32>` (works on `.npy` via pread and on `.tok.zst` via zeekstd seek), `tokshard::verify::verify`, `tokshard::enc::TokEncoder` trait.

## Measured (Apple M5, 10 cores, machine was shared/loaded ~7-9 load avg during runs, so treat as lower bounds)
Corpus: 52 MB text, 4497 docs (Rust/Python/markdown source), release build, `tokenizers` 0.23 `encode_fast`, tokenization time only (excl. read/write):

| tokenizer | tokens (B/tok) | 1 thread | 4 threads | 10 threads |
|---|---|---|---|---|
| GPT-2 (uint16) | 22.76M (2.29) | **3.05-3.45 M tok/s/core** (~7-8 MB/s) | 2.51 M/core (10.0 M total) | 1.57 M/core (15.7 M total) |
| DeepSeek-V3 (uint32) | 14.21M (3.66) | **1.76-1.83 M tok/s/core** (~6.5 MB/s) | 1.29 M/core (5.2 M total) | 0.84-0.89 M/core (8.4-8.9 M total) |

End-to-end `encode` wall (read+zstd decode+tokenize+write+sha256) is ~15-25% above tokenize time (reader thread overlaps; writer is serial): DeepSeek 6.8-7.2 M tok/s at 10 threads. Per-core scaling falls at 10 threads partly because of the load on the box and the M5 efficiency cores.
Code is token-dense in whitespace, so tokens/s is higher than for web text per byte of input; web text will be ~3-4x fewer tokens per MB.

### Compression (zstd seekable, level 3 unless noted), DeepSeek-V3 uint32 shard of 14.2M tokens (56.8 MB raw)
| frame tokens | file bytes | ratio vs raw uint32 | random 4096-token read |
|---|---|---|---|
| 4096 | 15.25 MB | 3.73x | 26 us (38k reads/s, 156 Mtok/s) |
| 65536 | 12.14 MB | 4.68x | 104 us (9.7k reads/s, 40 Mtok/s) |
| 1048576 | 10.11 MB | 5.62x | 1247 us (0.8k reads/s) |
| 65536, level 9 | 11.09 MB | 5.13x | 96 us |
| uncompressed npy | 56.85 MB | 1.0 | 2.9 us (344k reads/s, pread) |
GPT-2 uint16 shard (45.5 MB): 3.09x / 3.92x / 4.88x for the same three frame sizes. Level-3 compression did not measurably change `encode` wall time on this 14M-token run (1.96-2.06 s vs 1.96-2.10 s uncompressed; level 9: 2.41 s).
**Caveat**: this corpus is source code with many near-identical vendored crate versions, so ratios are optimistic; DS_SCALE_PLAN §3 estimates 1.5-2x for real web text on uint32 ids. Re-measure on real CC data. Reasonable default: 65536-token frames (read cost ~100 us, loss ~1.25x ratio vs 1M frames).
Sequential training reads should use big frames anyway: decode throughput is bounded by zstd (GB/s class), far above the ~28 MB/s the plan needs.

## `bpe` crate (github/rust-gems, 0.2.3) as alternative encoder - `--features bpe-rs --encoder bpe`
* It **does not load tokenizer.json or merge ranks.** API is `BytePairEncoding::from_dictionary(tokens: Vec<Vec<u8>>)` (id = position; or tiktoken files with feature `tiktoken`); it reverse-engineers merges from token structure and asserts every token encodes to itself (panics otherwise). It has no pre-tokenizer (the separate `bpe-openai` crate hard-codes cl100k/o200k regexes).
* Our bridge (`src/enc/bpe_alt.rs`): rebuild the dictionary from the byte-level `model.vocab` of tokenizer.json (inverting GPT-2 bytes->unicode, special/added tokens excluded and ids remapped), run the **tokenizers pre-tokenizer** for splitting, then `encode_via_backtracking` per split. Works for GPT-2 and DeepSeek-V3 (Sequence of Split regex + ByteLevel). Not usable for non-byte-level BPE (SentencePiece-style `▁` vocabs) without another mapping.
* Exactness: **bit-identical ids** to `tokenizers` on the 52 MB corpus for DeepSeek-V3 (same `raw_sha256`) and for GPT-2 (identical after excluding the 3 edge docs with a literal `<|endoftext|>`; the bpe path does not recognise special tokens in text). Test `bpe_encoder_matches_tokenizers`.
* Speed (same 52 MB, tokenization only):

| tokenizer | threads | tokenizers | bpe core + tokenizers pretok | speedup |
|---|---|---|---|---|
| GPT-2 | 1 | 3.45 M tok/s | 4.17 M tok/s | 1.21x |
| GPT-2 | 10 | 16.8 M | 20.0 M | 1.19x |
| DeepSeek-V3 | 1 | 1.83 M | 2.07 M | 1.13x |
| DeepSeek-V3 | 10 | 8.9 M | 10.1 M | 1.13x |

  Only +13-21%, not ~10x: the bpe crate's speedup is on the merge step, but pre-tokenization (onig regexes, run by `tokenizers` here) dominates the profile. A real gain needs a faster pre-tokenizer too (hand-written splitter, or `bpe-openai`-style regex for a tokenizer we own). Since we train our own tokenizer (LLM_PLAN §5, ~49k vocab) the cheap path is: keep `tokenizers`, revisit only if tokenization becomes the bottleneck (at 10 cores ~9-15 M tok/s = 1 B tokens in ~2 min, so it will not for the slice).

## Not done / known limits
* Writer is single-threaded (zstd + sha256 + idx); at >10 M tok/s with compression this becomes the cap. Shard-parallel encoding (split inputs across processes, one output dir each) is the easy way out.
* `ShardWriter::finish` for `.zst` relies on `BufWriter` drop-flush (zeekstd's `finish` does not return the writer); truncation would be caught by `verify` (sha/size), not at write time.
* Compatibility with OLMo-core / nanochat loaders is by construction (flat `.npy` uint16/uint32 with EOS between docs), **not tested** against those repos.
* No attributes-file/predicate filter (only `--keep-ids`), as specified.
* Special-token literals in text are not escaped (see above). Dolma `id` must be unique per input set for `verify` round-trip lookup.
