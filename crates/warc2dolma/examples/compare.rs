//! Dev bench: resiliparse vs dom_smoothie vs rs-trafilatura on every Nth HTML record. Not part of the pipeline.
use fastwarc::warc::iter::ArchiveIterator;
use std::io::{BufReader, Read};
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (path, every, max, outdir) = (
        &a[1],
        a[2].parse::<usize>().unwrap(),
        a[3].parse::<usize>().unwrap(),
        &a[4],
    );
    std::fs::create_dir_all(outdir).unwrap();
    let it = ArchiveIterator::new(BufReader::new(std::fs::File::open(path).unwrap()));
    let (mut n, mut k) = (0, 0);
    let (mut t1, mut t2, mut t3) = (0f64, 0f64, 0f64);
    for r in it {
        let Ok(r) = r else { continue };
        let mut r = r.borrow_mut();
        if r.record_type() != fastwarc::warc::record::WarcRecordType::Response {
            continue;
        }
        if r.http_headers().and_then(|h| h.status_code()) != Some(200) {
            continue;
        }
        if r.http_content_type().as_deref() != Some("text/html") {
            continue;
        }
        n += 1;
        if n % every != 0 {
            continue;
        }
        let mut b = Vec::new();
        r.reader_mut()
            .unwrap()
            .take(4 << 20)
            .read_to_end(&mut b)
            .unwrap();
        let url = r.headers().get("WARC-Target-URI").unwrap().to_string();
        let cs = r.http_charset().map(|s| s.to_string());
        let t = Instant::now();
        let e1 = warc2dolma::extract_text(&b, cs.as_deref()).text;
        t1 += t.elapsed().as_secs_f64();
        let html = warc2dolma::extract::decode_html(&b, cs.as_deref()).0;
        let t = Instant::now();
        let e2 = (|| -> Option<String> {
            let mut rd = dom_smoothie::Readability::new(html.as_str(), Some(&url), None).ok()?;
            Some(rd.parse().ok()?.text_content.to_string())
        })()
        .unwrap_or_default();
        t2 += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let e3 = rs_trafilatura::extract(&html)
            .map(|x| x.content_text)
            .unwrap_or_default();
        t3 += t.elapsed().as_secs_f64();
        println!(
            "{k:2} {:>6} resili={:>6} smoothie={:>6} trafil={:>6} {}",
            html.len(),
            e1.len(),
            e2.len(),
            e3.len(),
            &url[..url.len().min(70)]
        );
        for (nm, t) in [("resili", &e1), ("smoothie", &e2), ("trafil", &e3)] {
            std::fs::write(format!("{outdir}/{k:02}_{nm}.txt"), format!("{url}\n\n{t}")).unwrap();
        }
        k += 1;
        if k >= max {
            break;
        }
    }
    println!("time resili={t1:.2}s smoothie={t2:.2}s trafil={t3:.2}s");
}
