//! Encoding detection, DOM annotation (code fences, math) and resiliparse main-content extraction.
use encoding_rs::Encoding;
use resiliparse::extract::html2text::{ExtractOptions, Formatting, extract_plain_text};
use resiliparse::parse::encoding::{detect_encoding, html_meta_label, map_encoding_to_html5};
use resiliparse::parse::html::dom::node::ElementNode;
use resiliparse::parse::html::dom::traits::*;
use resiliparse::parse::html::tree::HtmlTree;
use resiliparse::parse::lang::detect_fast;

pub struct Extracted {
    pub text: String,
    pub encoding: &'static str,
}

/// Decode bytes to UTF-8: HTTP charset -> <meta> prescan -> uchardet; BOM wins (encoding_rs).
pub fn decode_html(bytes: &[u8], http_charset: Option<&str>) -> (String, &'static str) {
    let mut label = http_charset
        .and_then(|c| map_encoding_to_html5(c, false))
        .map(str::to_string);
    if label.is_none() {
        label = html_meta_label(bytes)
            .and_then(|l| map_encoding_to_html5(&l, false))
            .map(str::to_string);
    }
    let label = label.or_else(|| {
        detect_encoding(bytes, 131072)
            .and_then(|l| map_encoding_to_html5(&l, false).map(str::to_string))
    });
    let enc = label
        .as_deref()
        .and_then(|l| Encoding::for_label(l.as_bytes()))
        .unwrap_or(encoding_rs::UTF_8);
    let (s, used, _) = enc.decode(bytes);
    (s.into_owned(), used.name())
}

fn code_lang(pre: &ElementNode) -> String {
    for el in pre
        .query_selector_all("code")
        .map(|l| l.values())
        .unwrap_or_default()
    {
        for c in el.class_name().unwrap_or_default().split_whitespace() {
            if let Some(l) = c
                .strip_prefix("language-")
                .or_else(|| c.strip_prefix("lang-"))
            {
                return l.to_string();
            }
        }
    }
    String::new()
}

/// Wrap a TeX string in $..$ / $$..$$ delimiters.
fn wrap_tex(t: &str, display: bool) -> String {
    let t = t.trim();
    let t = t
        .strip_prefix("{\\displaystyle")
        .and_then(|x| x.strip_suffix('}'))
        .map(str::trim)
        .unwrap_or(t);
    if t.is_empty() {
        String::new()
    } else if display {
        format!("\n$${}$$\n", t)
    } else {
        format!(" ${}$ ", t)
    }
}

/// TeX source of an element that contains MathML: alttext, then TeX annotation, then text.
fn math_source(el: &ElementNode) -> Option<String> {
    let math = if el.local_name().as_deref() == Some("math") {
        Some(el.clone())
    } else {
        el.query_selector("math").ok().flatten()
    };
    if let Some(m) = &math {
        if let Some(a) = m.attribute("alttext").filter(|a| !a.trim().is_empty()) {
            return Some(a);
        }
        if let Ok(Some(ann)) = m.query_selector("annotation[encoding*='tex' i]") {
            if let Some(t) = ann.text_content().filter(|t| !t.trim().is_empty()) {
                return Some(t);
            }
        }
        return m
            .text_content()
            .map(|t| t.split_whitespace().collect::<Vec<_>>().join(" "))
            .filter(|t| !t.is_empty());
    }
    None
}

/// Rewrite code blocks into fences and math into $LaTeX$ before text extraction.
fn annotate(tree: &HtmlTree) {
    let Some(doc) = tree.document() else { return };
    let Some(body) = tree.body() else { return };
    let new_text = |s: &str| doc.create_text_node(s).ok();

    // Math wrappers first (rendered duplicates: KaTeX, MathJax v3, Wikipedia mwe-math).
    for sel in [
        ".katex-display",
        ".katex",
        "mjx-container",
        ".mwe-math-element",
        "math",
    ] {
        let Ok(list) = body.query_selector_all(sel) else {
            continue;
        };
        for el in list.values() {
            if el.parent_node().is_none() {
                continue;
            }
            let display = el.attribute("display").as_deref() == Some("block")
                || el.class_name().unwrap_or_default().contains("display")
                || el
                    .attribute("class")
                    .unwrap_or_default()
                    .contains("mwe-math-element")
                    && {
                        // block-level wikipedia math
                        el.query_selector(".mwe-math-mathml-display")
                            .ok()
                            .flatten()
                            .is_some()
                    };
            let src = math_source(&el).or_else(|| {
                el.query_selector("img[alt]")
                    .ok()
                    .flatten()
                    .and_then(|i| i.attribute("alt"))
            });
            if let Some(src) = src {
                let w = wrap_tex(&src, display);
                if !w.is_empty() {
                    if let Some(t) = new_text(&w) {
                        el.replace_with(&[t.as_noderef()]);
                    }
                }
            }
        }
    }
    // MathJax v2 TeX sources; drop rendered previews.
    if let Ok(list) = body.query_selector_all("script[type^='math/tex']") {
        for el in list.values() {
            let display = el.attribute("type").unwrap_or_default().contains("display");
            let w = wrap_tex(&el.text_content().unwrap_or_default(), display);
            if let Some(t) = new_text(&w) {
                el.replace_with(&[t.as_noderef()]);
            }
        }
    }
    if let Ok(list) = body.query_selector_all(
        ".MathJax_Preview, .MathJax, .MathJax_Display, .MathJax_SVG, .MathJax_CHTML",
    ) {
        for el in list.values() {
            if el.parent_node().is_some() {
                el.remove();
            }
        }
    }
    // Code blocks -> fenced.
    if let Ok(list) = body.query_selector_all("pre") {
        for el in list.values() {
            if el.parent_node().is_none() {
                continue;
            }
            let code = el.text_content().unwrap_or_default();
            let code = code.trim_matches('\n').trim_end();
            if code.trim().is_empty() {
                continue;
            }
            let fence = if code.contains("```") { "~~~" } else { "```" };
            let s = format!("\n{fence}{}\n{code}\n{fence}\n", code_lang(&el));
            el.set_text_content(&s);
        }
    }
}

pub fn extract_options() -> ExtractOptions {
    ExtractOptions {
        formatting: Formatting::Basic,
        main_content: true,
        list_bullets: true,
        alt_texts: false,
        links: false,
        form_fields: false,
        noscript: false,
        comments: false,
        ..Default::default()
    }
}

/// Collapse 3+ newlines to 2, trim each line's trailing space (outside fenced code), trim ends.
pub fn tidy(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_fence = false;
    let mut blanks = 0;
    for line in s.lines() {
        let t = line.trim_start();
        if t.starts_with("```") || t.starts_with("~~~") {
            in_fence = !in_fence;
        }
        let l = if in_fence {
            line.trim_end()
        } else {
            line.trim()
        };
        if l.is_empty() && !in_fence {
            blanks += 1;
            continue;
        }
        if !out.is_empty() {
            out.push('\n');
            if blanks > 0 && !in_fence {
                out.push('\n');
            } else if blanks > 0 {
                out.push('\n');
            }
        }
        blanks = 0;
        out.push_str(l);
    }
    out
}

pub fn extract_text(bytes: &[u8], http_charset: Option<&str>) -> Extracted {
    let (html, encoding) = decode_html(bytes, http_charset);
    let text = match HtmlTree::parse(&html) {
        Ok(tree) => {
            annotate(&tree);
            extract_plain_text(&tree, &extract_options()).unwrap_or_default()
        }
        Err(_) => String::new(),
    };
    Extracted {
        text: tidy(&text),
        encoding,
    }
}

/// (lang, score, rank). score = 1 - rank/1200 (resiliparse rank is a distance, not a probability).
pub fn detect_lang(text: &str) -> (String, f32, u32) {
    let sample: String = text.chars().take(4000).collect();
    match detect_fast(&sample, 1200, 1, None).first() {
        Some(m) => (
            m.language.to_string(),
            (1.0 - m.rank as f32 / 1200.0).clamp(0.0, 1.0),
            m.rank,
        ),
        None => ("und".to_string(), 0.0, u32::MAX),
    }
}
