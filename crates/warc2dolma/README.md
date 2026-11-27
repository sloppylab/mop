# warc2dolma

Common Crawl `.warc.gz` -> Dolma `documents/<name>.jsonl.zst` + per-file stats JSON. Glue only.

## Crates
- `fastwarc` 2.0.1 (WARC/gz reading, HTTP header parse) and `resiliparse` 2.0.1 (lexbor HTML parser, uchardet encoding detection,
  `extract::html2text` main-content extraction, `parse::lang::detect_fast` language ID) - both Rust, chatnoir-eu repo.
  resiliparse v2 DOES ship main-content extraction in Rust (`ExtractOptions{main_content:true}`), so no fallback needed.
- `encoding_rs` (decode), `rayon`, `zstd`, `xxhash-rust` (id = xxh3-128 hex of WARC-Record-ID), `clap`.

## Extractor choice (20 real pages, examples/compare.rs, `cargo run --release --example compare -- FILE 50 20 OUTDIR`)
| | resiliparse | dom_smoothie 0.20 | rs-trafilatura 0.2.2 |
|---|---|---|---|
| time for 20 pages | 0.02 s | 0.02 s | 0.09 s |
| paragraph structure | kept | whitespace-noisy, sometimes blank output (CJK page) | kept |
| boilerplate | some breadcrumbs/nav on shop pages | low on articles | lowest |
| hooks for code/math | DOM is mutable (we fence `<pre>`, rewrite math) | none | none |
Lengths agree within a few % on article pages; all three fail on index/landing pages. Chosen: resiliparse (required stack, native,
fast, mutable DOM so fences and LaTeX are inserted before extraction). rs-trafilatura is cleaner on a few pages (e.g. 5x more text
on a Chinese product page) and is the fallback to try if boilerplate matters more than speed.

## Behaviour
- keep `response` records, HTTP 200, `text/html` or `application/xhtml+xml`; payload capped at 4 MiB.
- encoding: HTTP charset -> `<meta>` prescan -> uchardet; BOM wins; decoded with encoding_rs.
- `<pre>` -> fenced block (```lang from `code.language-*`), math -> `$..$` / `$$..$$` (MathML `alttext`, TeX `<annotation>`, KaTeX,
  MathJax v2 `script[type=math/tex]`, Wikipedia `mwe-math-element`, rendered duplicates dropped). Images alt text off.
- language: resiliparse `detect_fast` (101 langs, char n-gram; rank is a distance not a probability): `lang_score = 1 - rank/1200`,
  raw `lang_rank` also stored; `und` if rank > 1200. NOT fastText; accuracy on short/Latin-script texts is mediocre.
- docs shorter than 20 chars are counted as `empty` and dropped (`--min-chars`).
- metadata: url, warc_url, WARC-Target-URI (same value; datamap-rs configs read different keys), warc_file, warc_record_id, lang,
  lang_score, lang_rank, content_type, html_bytes.
- streaming: one reader thread -> bounded channel (2 batches of <=256 records / 32 MB) -> rayon -> ordered zstd writer. RSS ~450 MB.
- truncated tail of a .warc.gz: fastwarc ends the stream silently; complete records are kept (stream errors are logged and stop reading).

## Usage
    cargo build --release
    target/release/warc2dolma FILE.warc.gz [more...] -o ../../data/dolma/cc_raw/documents -s ../../reports [-j N]
    cargo test

## Native deps (machine-local)
resiliparse's build.rs wants vcpkg+cmake+libclang. We avoided vcpkg/brew: built lexbor (SHA 145872a2, with resiliparse's
`vcpkg/ports/lexbor/patches/*`) and uchardet 0.0.8 with a local cmake into `.tools/prefix`, and `.cargo/config.toml` sets
`RESILIPARSE_USE_SYSTEM_LIBS=1 RESILIPARSE_STATIC_LIBS=1 BINDGEN_EXTRA_CLANG_ARGS=-I.tools/prefix/include LIBCLANG_PATH=<CLT> ` and
`-L native=.tools/prefix/lib` (absolute paths for this Mac; edit on other machines).

## Result on CC-MAIN-2026-47 ...00004.warc.gz (591 MB truncated download)
See ../../reports/warc2dolma_*.json and the final report.
