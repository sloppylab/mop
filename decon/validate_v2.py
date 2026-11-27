#!/usr/bin/env python3
"""Validate decon_v2.bff.  Run from conveyor/:  python3 -I decon/validate_v2.py   (writes reports/decon_v2.json)
(a) self-test per bench (original layout and reflowed to one line), v1 vs v2
(b) plant 20 eval items into copies of 20 slice docs
(c) the slice (data/slice/s5_gz), and, as a harder false-positive probe, the whole raw web set (13k docs incl. boilerplate pages)
Span offsets in bff attribute output are BYTE offsets into the UTF-8 text."""
import glob, gzip, json, os, random, re, shutil, subprocess, sys
from compression import zstd

ROOT = os.getcwd()
BFF = f'{ROOT}/vendor/bin/bff'
V1, V2 = f'{ROOT}/decon/decon.bff', f'{ROOT}/decon/decon_v2.bff'
W = f'{ROOT}/decon/_val'                      # scratch (deleted at the end)
TOK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]|\w+(?:['’.]\w+)*|[^\w\s]")
PROXY = set("gpqa_diamond mmlu mmlu_pro arc_easy arc_challenge hellaswag piqa winogrande boolq openbookqa commonsenseqa siqa gsm8k math_500 math_full "
            "aime_2024 aime_2025 aime_2026 humaneval humaneval_plus mbpp mbpp_plus bbh drop triviaqa nq_open squad squad_v2 cruxeval ds1000 multipl_e "
            "swebench_verified ifeval".split())

def run_bff(inp, out, bff_file, thr=0.8):
    shutil.rmtree(out, ignore_errors=True)
    subprocess.run([BFF, 'bff', '--inputs', inp, '--output-directory', out, '--bloom-filter-file', bff_file, '--expected-ngram-count', '100000000',
                    '--fp-rate', '1e-6', '--min-ngram-size', '13', '--max-ngram-size', '13', '--filtering-threshold', str(thr),
                    '--no-update-bloom-filter', '--no-save-bloom-filter', '--annotate-attribute-only', '--no-progress'],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def read_attr(out):
    for f in sorted(glob.glob(f'{out}/**/*.json*.gz', recursive=True)):
        for l in gzip.open(f, 'rt'):
            yield os.path.basename(f), json.loads(l)

def span_ok(text, spans):
    """post-filter (decon/postfilter rule): keep a span only if its text has >=6 alphabetic tokens and >=8 distinct tokens,
    i.e. is not a run of numbers / punctuation / a code idiom that happens to be a 13-gram of some reference paragraph."""
    b = text.encode()
    good = []
    for s, e in spans:
        tk = TOK.findall(b[s:e].decode(errors='ignore'))
        if sum(1 for t in tk if t[0].isalpha()) >= 6 and len(set(tk)) >= 8: good.append([s, e])
    return good

def flaggable(text): return any(len(TOK.findall(p)) >= 13 for p in text.split('\n'))

def write_gz(path, docs):
    with gzip.open(path, 'wt') as w:
        for d in docs: w.write(json.dumps(d, ensure_ascii=False) + '\n')

def main():
    shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
    rep = {}
    # ---------------- (a) self-test ----------------
    srcdir = f'{ROOT}/decon/bff_input'
    reflow = f'{W}/reflow'; os.makedirs(reflow)
    for f in glob.glob(f'{srcdir}/*.jsonl.gz'):
        docs = [json.loads(l) for l in gzip.open(f, 'rt')]
        for d in docs: d['text'] = re.sub(r'\s*\n\s*', ' ', d['text'])
        write_gz(f'{reflow}/{os.path.basename(f)}', docs)
    res = {}
    for tag, inp in (('orig', srcdir), ('reflow', reflow)):
        for v, bf in (('v1', V1), ('v2', V2)):
            run_bff(inp, f'{W}/self_{tag}_{v}', bf)
            for fn, d in read_attr(f'{W}/self_{tag}_{v}'):
                b = fn[:-len('.jsonl.gz')]
                r = res.setdefault(b, {'n': 0, 'flaggable': 0});
                if tag == 'orig' and v == 'v1': r['n'] += 1; r['flaggable'] += flaggable(d['text'])
                r[f'{tag}_{v}'] = r.get(f'{tag}_{v}', 0) + bool(d.get('bff_duplicate_spans'))
    for b, r in res.items():
        r['group'] = 'proxy' if b in PROXY else 'registry'
        for k in ('orig_v1', 'orig_v2', 'reflow_v1', 'reflow_v2'): r[k + '_rate'] = round(r[k] / r['n'], 4)
        r['flaggable_rate'] = round(r['flaggable'] / r['n'], 4)
        r['orig_v2_of_flaggable'] = round(r['orig_v2'] / max(1, r['flaggable']), 4)
    rep['selftest'] = res
    px = [b for b in res if b in PROXY]
    rep['selftest_summary'] = {
        'proxy_benches': len(px),
        'proxy_orig_v2_ge70pct_of_all_items': sorted(b for b in px if res[b]['orig_v2_rate'] >= 0.70) and len([b for b in px if res[b]['orig_v2_rate'] >= 0.70]),
        'proxy_below_70pct_orig_v2': {b: [res[b]['orig_v2_rate'], res[b]['flaggable_rate'], res[b]['reflow_v2_rate']] for b in px if res[b]['orig_v2_rate'] < 0.70},
        'proxy_reflow_v2_ge70': len([b for b in px if res[b]['reflow_v2_rate'] >= 0.70]),
        'proxy_reflow_v1_ge70': len([b for b in px if res[b]['reflow_v1_rate'] >= 0.70]),
        'note': 'bff works per paragraph (line) and ignores paragraphs < 13 tokens, so an item whose every line is short cannot be flagged in its original layout; flaggable_rate is that ceiling'}

    # ---------------- (c) slice + raw web ----------------
    web_hits = {}
    for name, inp in (('slice', f'{ROOT}/data/slice/s5_gz'), ('raw_web', f'{W}/raw_gz')):
        if name == 'raw_web':
            os.makedirs(inp)
            for f in glob.glob(f'{ROOT}/data/dolma/cc_raw/documents/*.zst'):
                with gzip.open(f'{inp}/{os.path.basename(f)[:-4]}.gz', 'wt') as w:
                    for l in zstd.open(f, 'rt'): w.write(l)
        out = {}
        for v, bf in (('v1', V1), ('v2', V2)):
            run_bff(inp, f'{W}/{name}_{v}', bf)
            hits, n = [], 0
            for fn, d in read_attr(f'{W}/{name}_{v}'):
                n += 1
                if d.get('bff_duplicate_spans'):
                    sp = span_ok(d['text'], d['bff_duplicate_spans'])
                    b = d['text'].encode()
                    hits.append({'id': d['id'], 'chars': len(d['text']), 'n_spans': len(d['bff_duplicate_spans']), 'n_spans_after_postfilter': len(sp),
                                 'first_span': b[d['bff_duplicate_spans'][0][0]:d['bff_duplicate_spans'][0][1]].decode(errors='ignore')[:200]})
            out[v] = {'docs': n, 'hit_docs': len(hits), 'hit_docs_after_postfilter': sum(1 for h in hits if h['n_spans_after_postfilter']), 'hits': hits}
        web_hits[name] = out
    rep['slice'] = web_hits['slice']
    rep['raw_web'] = web_hits['raw_web']

    # ---------------- (b) planting ----------------
    rnd = random.Random(20261127)
    plan = {'gsm8k': 4, 'mmlu': 4, 'humaneval': 4, 'mbpp': 4, 'swebench_verified': 4}
    ref_ok = {}
    for b in plan:
        ok = set()
        for l in gzip.open(f'{ROOT}/decon/bff_input_v2/{b}.jsonl.gz', 'rt'): ok.add(json.loads(l)['id'])
        ref_ok[b] = ok
    items, unflag = [], {}
    for b, k in plan.items():
        pool = []
        for l in zstd.open(f'{ROOT}/decon/documents/{b}.jsonl.zst', 'rt'):
            d = json.loads(l); pool.append(d)
        cand = [d for d in pool if flaggable(d['text']) and d['id'] in ref_ok[b]]
        unflag[b] = {'items': len(pool), 'flaggable_and_in_v2_reference': len(cand)}
        for d in rnd.sample(cand, k):
            t = d['text'][:3000] if b == 'swebench_verified' else d['text']
            items.append({'bench': b, 'id': d['id'], 'text': t})
    base = []
    for fn, d in read_attr(f'{W}/slice_v2'):
        if len(d['text']) > 800 and not d.get('bff_duplicate_spans'): base.append(d)
    rnd.shuffle(base); base = base[:20]
    planted, planted_flat, meta = [], [], {'planted': [], 'planted_reflow': []}
    for it, d in zip(items, base):
        paras = d['text'].split('\n'); mid = len(paras) // 2
        for tag, lst, txt in (('planted', planted, it['text']), ('planted_reflow', planted_flat, re.sub(r'\s*\n\s*', ' ', it['text']))):
            nt = '\n'.join(paras[:mid] + ['', txt, ''] + paras[mid:])
            lst.append({'id': d['id'], 'text': nt})
            s0 = nt.encode().find(txt.encode()); meta[tag].append((s0, s0 + len(txt.encode())))
    for tag, docs in (('planted', planted), ('planted_reflow', planted_flat)):
        os.makedirs(f'{W}/{tag}_in'); write_gz(f'{W}/{tag}_in/p.jsonl.gz', docs)
    pl = {}
    for tag in ('planted', 'planted_reflow'):
        for v, bf in (('v1', V1), ('v2', V2)):
            run_bff(f'{W}/{tag}_in', f'{W}/{tag}_{v}', bf)
            got = {}
            for _, d in read_attr(f'{W}/{tag}_{v}'): got[d['id']] = d
            flagged = 0; per = []
            for it, d0, (s0, e0) in zip(items, base, meta[tag]):
                d = got[d0['id']]
                hit = any(s < e0 and e > s0 for s, e in d.get('bff_duplicate_spans', []))   # span overlaps the planted region
                flagged += hit; per.append({'bench': it['bench'], 'item': it['id'], 'flagged': hit})
            pl[f'{tag}_{v}'] = {'flagged': flagged, 'of': len(items), 'per_item': per}
    rep['planting'] = {'selection': unflag, 'seed': 20261127, **pl}

    json.dump(rep, open(f'{ROOT}/reports/decon_v2.json', 'w'), ensure_ascii=False, indent=1)
    shutil.rmtree(W, ignore_errors=True)
    s = rep['selftest_summary']
    print('selftest proxy:', {k: v for k, v in s.items() if k != 'note'})
    for k in ('slice', 'raw_web'):
        print(k, {v: (rep[k][v]['docs'], rep[k][v]['hit_docs'], rep[k][v]['hit_docs_after_postfilter']) for v in ('v1', 'v2')})
    print('planting', {k: f"{v['flagged']}/{v['of']}" for k, v in rep['planting'].items() if k.startswith('planted')})

main()
