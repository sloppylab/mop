//! WARC -> Dolma glue: HTML payload bytes -> UTF-8 -> main-content text (code fences, math kept) -> doc.
pub mod extract;
pub mod pipeline;
pub use extract::{Extracted, extract_text};
