use std::io::Read;
use warc2dolma::extract::{decode_html, detect_lang};
use warc2dolma::extract_text;
use warc2dolma::pipeline::{Config, doc_id, process_file};

const LONG: &str = "This is a reasonably long paragraph of English prose so that the main content heuristics and language detection have something to chew on.";

#[test]
fn encoding_latin1_via_http_charset_and_meta() {
    let html = b"<html><head><meta charset=\"iso-8859-1\"></head><body><p>Caf\xe9 cr\xe8me br\xfbl\xe9e is a classic French dessert served in many caf\xe9s everywhere.</p></body></html>";
    let (s, enc) = decode_html(html, None);
    assert_eq!(enc, "windows-1252");
    assert!(s.contains("Café crème brûlée"), "{s}");
    let (s2, _) = decode_html(html, Some("ISO-8859-1"));
    assert!(s2.contains("Café"));
    // UTF-8 default, and Shift_JIS detected/declared
    let sj = encoding_rs::SHIFT_JIS.encode("<html><head><meta charset=\"shift_jis\"></head><body><p>日本語のテキストです。これは文章です。</p></body></html>").0.into_owned();
    let t = extract_text(&sj, None).text;
    assert!(t.contains("日本語のテキスト"), "{t}");
}

#[test]
fn empty_page_gives_empty_text() {
    assert_eq!(extract_text(b"", None).text, "");
    assert_eq!(extract_text(b"<html><body></body></html>", None).text, "");
    assert_eq!(
        extract_text(
            b"<html><body><script>var a=1;</script><style>p{}</style></body></html>",
            None
        )
        .text,
        ""
    );
}

#[test]
fn code_block_is_fenced_and_keeps_indentation() {
    let html = format!(
        "<html><body><article><h1>T</h1><p>{LONG}</p><pre><code class=\"language-rust\">fn main() {{\n    println!(\"hi\");\n}}</code></pre><p>{LONG}</p></article></body></html>"
    );
    let t = extract_text(html.as_bytes(), None).text;
    assert!(
        t.contains("```rust\nfn main() {\n    println!(\"hi\");\n}\n```"),
        "{t}"
    );
}

#[test]
fn math_alttext_annotation_and_mathjax_kept() {
    let html = format!(
        "<html><body><article><p>{LONG}</p>\
         <p>Euler: <math alttext=\"e^{{i\\pi}}+1=0\"><mi>e</mi></math> holds.</p>\
         <p>Gauss <span class=\"katex\"><span class=\"katex-mathml\"><math><semantics><mrow><mi>x</mi></mrow><annotation encoding=\"application/x-tex\">\\int_0^1 x\\,dx</annotation></semantics></math></span><span class=\"katex-html\">RENDERED_DUP</span></span> done.</p>\
         <p>Old <script type=\"math/tex\">a^2+b^2=c^2</script> style.</p><p>{LONG}</p></article></body></html>"
    );
    let t = extract_text(html.as_bytes(), None).text;
    assert!(t.contains("$e^{i\\pi}+1=0$"), "{t}");
    assert!(t.contains("$\\int_0^1 x\\,dx$"), "{t}");
    assert!(!t.contains("RENDERED_DUP"), "{t}");
    assert!(t.contains("$a^2+b^2=c^2$"), "{t}");
}

#[test]
fn language_id_english() {
    let (l, score, _) = detect_lang(&LONG.repeat(3));
    assert_eq!(l, "en");
    assert!(score > 0.3);
}

#[test]
fn stable_ids() {
    assert_eq!(doc_id("<urn:uuid:abc>"), doc_id("<urn:uuid:abc>"));
    assert_ne!(doc_id("<urn:uuid:abc>"), doc_id("<urn:uuid:abd>"));
}

fn warc_record(rtype: &str, id: &str, url: &str, http: &str, body: &str) -> Vec<u8> {
    let block = format!("{http}\r\n\r\n{body}");
    format!(
        "WARC/1.0\r\nWARC-Type: {rtype}\r\nWARC-Record-ID: <urn:uuid:{id}>\r\nWARC-Date: 2026-11-06T12:00:00Z\r\nWARC-Target-URI: {url}\r\nContent-Type: application/http; msgtype=response\r\nContent-Length: {}\r\n\r\n{block}\r\n\r\n",
        block.len()
    ).into_bytes()
}

#[test]
fn end_to_end_skips_non_200_and_non_html() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("e2e");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let page = format!("<html><body><article><h1>Hello</h1><p>{LONG}</p></article></body></html>");
    let mut w = Vec::new();
    w.extend(warc_record(
        "response",
        "1",
        "http://a.example/ok",
        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8",
        &page,
    ));
    w.extend(warc_record(
        "response",
        "2",
        "http://a.example/404",
        "HTTP/1.1 404 Not Found\r\nContent-Type: text/html",
        &page,
    ));
    w.extend(warc_record(
        "response",
        "3",
        "http://a.example/301",
        "HTTP/1.1 301 Moved\r\nContent-Type: text/html",
        &page,
    ));
    w.extend(warc_record(
        "response",
        "4",
        "http://a.example/img",
        "HTTP/1.1 200 OK\r\nContent-Type: image/png",
        "PNGDATA",
    ));
    w.extend(warc_record(
        "response",
        "5",
        "http://a.example/empty",
        "HTTP/1.1 200 OK\r\nContent-Type: text/html",
        "<html><body></body></html>",
    ));
    w.extend(warc_record(
        "request",
        "6",
        "http://a.example/ok",
        "GET / HTTP/1.1\r\nHost: a.example",
        "",
    ));
    let inp = dir.join("t.warc");
    std::fs::write(&inp, w).unwrap();
    let st = process_file(
        &inp,
        &dir.join("documents"),
        &dir.join("stats"),
        &Config::default(),
    )
    .unwrap();
    assert_eq!(st.response_records, 5);
    assert_eq!(st.http_non_200, 2);
    assert_eq!(st.non_html, 1);
    assert_eq!(st.html_200, 2);
    assert_eq!(st.extracted, 1);
    assert_eq!(st.empty, 1);
    let mut s = String::new();
    zstd::stream::Decoder::new(std::fs::File::open(dir.join("documents/t.jsonl.zst")).unwrap())
        .unwrap()
        .read_to_string(&mut s)
        .unwrap();
    let docs: Vec<serde_json::Value> = s
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(docs.len(), 1);
    let d = &docs[0];
    assert_eq!(d["source"], "cc");
    assert_eq!(d["created"], "2026-11-06T12:00:00Z");
    assert_eq!(d["metadata"]["url"], "http://a.example/ok");
    assert_eq!(d["metadata"]["warc_url"], "http://a.example/ok");
    assert_eq!(d["metadata"]["WARC-Target-URI"], "http://a.example/ok");
    assert_eq!(d["metadata"]["lang"], "en");
    assert!(
        d["text"]
            .as_str()
            .unwrap()
            .contains("reasonably long paragraph")
    );
    assert!(dir.join("stats/warc2dolma_t.json").exists());
}
