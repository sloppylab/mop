"""Stage 6: mixture selection over tagged Dolma docs (tag-don't-delete -> select at mix time).
Rules: exact dup keep-first (by hash), MinHash keep cc_idx==0, drop bff-contaminated ids, optional edu threshold.
Usage: python3 -I select.py IN_DIR OUT_DIR [--decon BFF_OUT_DIR] [--min-edu P] [--name NAME]
"""
import argparse, glob, gzip, json, os, compression.zstd as z
ap = argparse.ArgumentParser()
ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--decon'); ap.add_argument('--min-edu', type=float, default=None)
a = ap.parse_args()
contam = set()
if a.decon:
    for f in glob.glob(os.path.join(a.decon, '**/*.json*.gz'), recursive=True):
        for l in gzip.open(f, 'rt'):
            d = json.loads(l)
            if d.get('bff_duplicate_spans'): contam.add(d['id'])
seen, stats = set(), dict(inp=0, exact_dup=0, near_dup=0, contaminated=0, low_edu=0, kept=0)
os.makedirs(a.out, exist_ok=True)
for f in sorted(glob.glob(os.path.join(a.inp, '*.jsonl.zst'))):
    with z.open(os.path.join(a.out, os.path.basename(f)), 'wt') as w:
        for l in z.open(f, 'rt'):
            d = json.loads(l); m = d['metadata']; stats['inp'] += 1
            h = m.get('exact_dup', {}).get('hash')
            if h in seen: stats['exact_dup'] += 1; continue
            seen.add(h)
            if m.get('minhash', {}).get('cc_idx', 0) > 0: stats['near_dup'] += 1; continue
            if d['id'] in contam: stats['contaminated'] += 1; continue
            if a.min_edu is not None and m['edu'].get('__label__edu', 0) < a.min_edu: stats['low_edu'] += 1; continue
            stats['kept'] += 1; w.write(json.dumps(d, ensure_ascii=False) + '\n')
print(json.dumps(stats))
