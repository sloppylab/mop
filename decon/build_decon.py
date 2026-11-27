#!/usr/bin/env python3
"""Build decontamination reference set (Dolma docs) from public HF datasets.
run: .venv/bin/python -I build_decon.py [--only name,name]
writes raw/, documents/, MANIFEST.json, ngrams13.json, skipped.json. Registry DB opened read-only."""
import json, os, re, sys, time, sqlite3, io, csv, gzip, hashlib, datetime, fnmatch
import requests, zstandard, pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
RAW, DOCS = os.path.join(HERE, "raw"), os.path.join(HERE, "documents")
DB = "file:/Users/rumata/disk/sloppylab/zoo/registry.db?mode=ro"
HF = "https://huggingface.co"
NOW = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
FILE_CAP = 300 * 2**20
RAW_BUDGET = 2.5 * 2**30
raw_used = 0
S = requests.Session()
if os.environ.get("HF_TOKEN"): S.headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]

def get(url, **kw):
    for i in range(4):
        try:
            r = S.get(url, timeout=60, **kw)
            if r.status_code in (429, 502, 503): time.sleep(2 + 3 * i); continue
            return r
        except requests.RequestException:
            time.sleep(2 + 3 * i)
    return None

L = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
def j(*parts): return "\n".join(str(p).strip() for p in parts if p not in (None, "") and str(p).strip())
def mc(q, choices, ans=None):
    t = j(q, *[f"{L[i]}. {c}" for i, c in enumerate(choices)])
    if isinstance(ans, int) and 0 <= ans < len(choices): t += f"\nAnswer: {L[ans]}. {choices[ans]}"
    return t
def lab(r, key="choices", ans="answerKey", stem="question"):
    c = r[key]; d = dict(zip(c["label"], c["text"]))
    return j(r[stem], *[f"{a}. {b}" for a, b in d.items()], "Answer: " + str(d.get(r[ans], "")))

CUR = {
 "mmlu": dict(repo="cais/mmlu", configs=["all"], splits=["test", "validation", "dev"], fmt=lambda r: mc(r["question"], r["choices"], r["answer"])),
 "mmlu_pro": dict(repo="TIGER-Lab/MMLU-Pro", splits=["test", "validation"], fmt=lambda r: mc(r["question"], r["options"], r["answer_index"])),
 "arc_easy": dict(repo="allenai/ai2_arc", configs=["ARC-Easy"], splits=["test", "validation"], fmt=lab),
 "arc_challenge": dict(repo="allenai/ai2_arc", configs=["ARC-Challenge"], splits=["test", "validation"], fmt=lab),
 "hellaswag": dict(repo="Rowan/hellaswag", splits=["validation", "test"], fmt=lambda r: j(r["ctx"], *r["endings"], "Answer: " + (r["endings"][int(r["label"])] if str(r["label"]).isdigit() else ""))),
 "piqa": dict(repo="baber/piqa", splits=["validation", "test"], fmt=lambda r: j(r["goal"], r["sol1"], r["sol2"], "Answer: " + (r["sol1"] if r.get("label") == 0 else r["sol2"] if r.get("label") == 1 else ""))),
 "winogrande": dict(repo="allenai/winogrande", configs=["winogrande_xl"], splits=["validation", "test"], fmt=lambda r: j(r["sentence"], r["option1"], r["option2"], "Answer: " + {"1": r["option1"], "2": r["option2"]}.get(str(r["answer"]), ""))),
 "boolq": dict(repo="google/boolq", splits=["validation"], fmt=lambda r: j(r["question"], r["passage"], "Answer: " + str(r["answer"]))),
 "openbookqa": dict(repo="allenai/openbookqa", configs=["main"], splits=["test", "validation"], fmt=lambda r: lab(r, stem="question_stem")),
 "commonsenseqa": dict(repo="tau/commonsense_qa", splits=["validation", "test"], fmt=lab),
 "siqa": dict(repo="lighteval/siqa", splits=["validation"], fmt=lambda r: j(r["context"], r["question"], r["answerA"], r["answerB"], r["answerC"], "Answer: " + {"1": r["answerA"], "2": r["answerB"], "3": r["answerC"]}.get(str(r["label"]), ""))),
 "gsm8k": dict(repo="openai/gsm8k", configs=["main"], splits=["test"], fmt=lambda r: j(r["question"], r["answer"])),
 "math_500": dict(repo="HuggingFaceH4/MATH-500", splits=["test"], fmt=lambda r: j(r["problem"], r["solution"], r["answer"])),
 "math_full": dict(repo="DigitalLearningGmbH/MATH-lighteval", splits=["test"], fmt=lambda r: j(r["problem"], r["solution"])),
 "aime_2024": dict(repo="HuggingFaceH4/aime_2024"),
 "aime_2025": dict(repo="math-ai/aime25"),
 "aime_2026": dict(repo="math-ai/aime26"),
 "humaneval": dict(repo="openai/openai_humaneval", splits=["test"], fmt=lambda r: j(r["prompt"], r["canonical_solution"], r["test"])),
 "humaneval_plus": dict(repo="evalplus/humanevalplus", splits=["test"], fmt=lambda r: j(r["prompt"], r["canonical_solution"], r["test"])),
 "mbpp": dict(repo="google-research-datasets/mbpp", configs=["full"], splits=["test", "validation", "prompt"], fmt=lambda r: j(r["text"], r["code"], *r["test_list"], *(r.get("challenge_test_list") or []))),
 "mbpp_plus": dict(repo="evalplus/mbppplus", splits=["test"], fmt=lambda r: j(r["prompt"], r["code"], *r["test_list"])),
 "livecodebench": dict(repo="livecodebench/code_generation_lite", fmt=lambda r: j(r.get("question_title"), r.get("question_content"), r.get("starter_code"))),
 "bbh": dict(repo="maveriq/bigbenchhard", fmt=lambda r: j(r["input"], r["target"])),
 "drop": dict(repo="ucinlp/drop", splits=["validation"], fmt=lambda r: j(r["passage"], r["question"], *((r.get("answers_spans") or {}).get("spans") or []))),
 "triviaqa": dict(repo="mandarjoshi/trivia_qa", configs=["rc.nocontext"], splits=["validation"], fmt=lambda r: j(r["question"], r["answer"]["value"], *r["answer"]["aliases"][:3])),
 "nq_open": dict(repo="google-research-datasets/nq_open", splits=["validation"], fmt=lambda r: j(r["question"], *r["answer"])),
 "squad": dict(repo="rajpurkar/squad", splits=["validation"], fmt=lambda r: j(r["context"], r["question"], *r["answers"]["text"][:1])),
 "squad_v2": dict(repo="rajpurkar/squad_v2", splits=["validation"], fmt=lambda r: j(r["context"], r["question"], *r["answers"]["text"][:1])),
 "cruxeval": dict(repo="cruxeval-org/cruxeval", splits=["test"], fmt=lambda r: j(r["code"], r["input"], r["output"])),
 "ds1000": dict(repo="xlangai/DS-1000", splits=["test"], fmt=lambda r: j(r["prompt"], r["reference_code"], r["code_context"])),
 "multipl_e": dict(repo="nuprl/MultiPL-E", configs="humaneval-*|mbpp-*", splits=["test"], fmt=lambda r: j(r["prompt"], r["tests"])),
 "swebench_verified": dict(repo="SWE-bench/SWE-bench_Verified", splits=["test"], fmt=lambda r: j(r["problem_statement"], r.get("hints_text"), r["patch"], r["test_patch"])),
 "ifeval": dict(repo="google/IFEval", fmt=lambda r: r["prompt"]),
}
GPQA_CSV = "https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv"

NOISE = re.compile(r"^(id|.*_id|uid|idx|index|url|.*url|link|path|.*path|image.*|.*img.*|license|date|.*_at|timestamp|source|difficulty|level|category|tags?|metadata|.*hash|.*sha.*|version|created.*|repo|base_commit|environment_setup_commit|split|subject|type|language|lang)$", re.I)
def flat(v, out, depth=0):
    if v is None or depth > 6: return
    if isinstance(v, str):
        if v.strip(): out.append(v[:100000])
    elif isinstance(v, dict):
        for k, x in v.items():
            if not NOISE.match(str(k)): flat(x, out, depth + 1)
    elif isinstance(v, (list, tuple)):
        for x in v: flat(x, out, depth + 1)
def generic(r):
    out = []; flat(r, out); return "\n".join(out)

def rows_of(path):
    p = path.lower()
    if p.endswith(".parquet"):
        f = pq.ParquetFile(path)
        keep = [fl.name for fl in f.schema_arrow if "binary" not in str(fl.type) and "image" not in fl.name.lower()]
        for b in f.iter_batches(batch_size=2000, columns=keep): yield from b.to_pylist()
    elif p.endswith((".jsonl", ".jsonl.gz", ".json", ".json.gz")):
        op = gzip.open if p.endswith(".gz") else open
        with op(path, "rt", encoding="utf-8") as fh: txt = fh.read()
        try:
            d = json.loads(txt)
            if isinstance(d, dict): d = d.get("data") if isinstance(d.get("data"), list) else next((v for v in d.values() if isinstance(v, list)), [d])
            yield from (x if isinstance(x, dict) else {"text": x} for x in d)
        except json.JSONDecodeError:
            for line in txt.splitlines():
                if line.strip(): yield json.loads(line)
    elif p.endswith((".csv", ".tsv")):
        csv.field_size_limit(2**30)
        with open(path, newline="", encoding="utf-8") as fh:
            yield from csv.DictReader(fh, delimiter="\t" if p.endswith(".tsv") else ",")

def download(url, dest):
    global raw_used
    if os.path.exists(dest): return True
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    r = get(url, stream=True)
    if r is None or r.status_code != 200: return False
    n = int(r.headers.get("content-length") or 0)
    if n > FILE_CAP or raw_used + n > RAW_BUDGET: r.close(); return "toobig"
    t0 = time.time()
    try:
        with open(dest + ".part", "wb") as fh:
            for ch in r.iter_content(1 << 20):
                fh.write(ch)
                if time.time() - t0 > 240: raise TimeoutError("download deadline")
    except Exception:
        try: os.remove(dest + ".part")
        except OSError: pass
        return False
    os.rename(dest + ".part", dest); raw_used += os.path.getsize(dest)
    return True

SPLIT_OK = re.compile(r"test|valid|val|dev|eval|bench|prompt|main$", re.I)
def pick_splits(avail, want):
    if want: return [s for s in avail if s in want]
    return [s for s in avail if SPLIT_OK.search(s)] or list(avail)

def meta(repo):
    r = get(f"{HF}/api/datasets/{repo}")
    if r is None: return None, "network error"
    if r.status_code in (401, 403): return None, "gated (needs HF token)"
    if r.status_code == 404: return None, "not found on HF"
    if r.status_code != 200: return None, f"HTTP {r.status_code}"
    d = r.json()
    if d.get("gated"): return None, "gated (needs HF token)"
    lic = (d.get("cardData") or {}).get("license") or next((t.split(":", 1)[1] for t in d.get("tags", []) if t.startswith("license:")), None)
    return dict(sha=d.get("sha"), license=lic, siblings=[s["rfilename"] for s in d.get("siblings", [])]), None

def collect_files(bench, repo, m, cfgsel, splits):
    out = []
    pr = get(f"{HF}/api/datasets/{repo}/parquet")
    if pr is not None and pr.status_code == 200 and pr.json():
        tree = pr.json(); cfgs = list(tree)
        if isinstance(cfgsel, list): cfgs = [c for c in cfgs if c in cfgsel]
        elif isinstance(cfgsel, str): cfgs = [c for c in cfgs if any(fnmatch.fnmatch(c, g) for g in cfgsel.split("|"))]
        for c in cfgs:
            for s in pick_splits(list(tree[c]), splits):
                for i, u in enumerate(tree[c][s]):
                    ok = download(u, os.path.join(RAW, bench, c.replace("/", "_"), f"{s}-{i}.parquet"))
                    if ok is True: out.append((c, s, os.path.join(RAW, bench, c.replace("/", "_"), f"{s}-{i}.parquet")))
                    elif ok == "toobig": return out, "file over size cap"
        if out: return out, None
    fs = [f for f in m["siblings"] if f.lower().endswith((".parquet", ".jsonl", ".jsonl.gz", ".json", ".json.gz", ".csv", ".tsv")) and not f.startswith(".")]
    fs = [f for f in fs if not re.search(r"dataset_info|croissant|package\.json|config\.json", f, re.I)]
    if splits: sel = [f for f in fs if any(s in f.lower() for s in splits)]
    else: sel = [f for f in fs if SPLIT_OK.search(f)] or [f for f in fs if "train" not in f.lower()] or fs
    for f in sel[:60]:
        dest = os.path.join(RAW, bench, "files", f)
        ok = download(f"{HF}/datasets/{repo}/resolve/{m['sha']}/{f}", dest)
        if ok is True:
            sp = next((s for s in ("test", "validation", "valid", "dev", "eval", "train") if s in f.lower()), "all")
            out.append((os.path.dirname(f) or "default", sp, dest))
        elif ok == "toobig": return out, "file over size cap"
    return out, (None if out else "no readable data files")

TOK = re.compile(r"[^\W_]+", re.U)
def ngram_hashes(t, n=13):
    w = TOK.findall(t.lower())
    return {hash(" ".join(w[i:i + n])) for i in range(len(w) - n + 1)}, len(w)

BLOCK = ("modotte_", "shadena_mathnet", "qwen_agentworldbench", "hongzhuyi_vdebench")
def build(bench, repo, fmt, configs, splits, extra):
    if bench.startswith(BLOCK): return None, ("deferred: size (slow network)" if bench.startswith(("qwen", "hongzhuyi")) else "not an eval set (training corpus)")
    m, err = meta(repo)
    if err: return None, err
    files, err = collect_files(bench, repo, m, configs, splits)
    if not files: return None, err
    os.makedirs(DOCS, exist_ok=True)
    outp = os.path.join(DOCS, bench + ".jsonl.zst")
    n = nbytes = ntok = 0; grams = set(); idx = {}
    with open(outp, "wb") as fo, zstandard.ZstdCompressor(level=10).stream_writer(fo) as w:
        for cfg, sp, path in files:
            if not splits and sp == "train" and path.endswith(".parquet") and pq.ParquetFile(path).metadata.num_rows > 50000: continue
            for r in rows_of(path):
                try: text = (fmt or generic)(r)
                except Exception: text = generic(r)
                if not text or not text.strip(): continue
                i = idx.get(sp, 0); idx[sp] = i + 1
                doc = {"id": f"{bench}/{sp}/{i}", "text": text, "source": f"decon:{bench}", "added": NOW, "created": NOW,
                       "metadata": {"bench": bench, "split": sp, "hf_repo": repo, "revision": m["sha"], "config": cfg}}
                w.write((json.dumps(doc, ensure_ascii=False) + "\n").encode()); n += 1; nbytes += len(text.encode())
                g, k = ngram_hashes(text); grams |= g; ntok += k
    if extra.get("group") == "registry" and n > 30000:
        os.remove(outp); return None, f"not an eval set (train-style corpus, {n} rows)"
    if n == 0:
        os.remove(outp); return None, "no rows extracted (only large train splits?)"
    return dict(bench=bench, repo=repo, revision=m["sha"], license=m["license"], items=n, text_bytes=nbytes,
                zst_bytes=os.path.getsize(outp), splits=idx, configs=sorted({c for c, _, _ in files}), tokens=ntok,
                unique_13grams=len(grams), **extra), grams

def gpqa():
    r = get(GPQA_CSV)
    if r is None or r.status_code != 200: return None, "gpqa csv unreachable"
    dest = os.path.join(RAW, "gpqa_diamond", "gpqa_diamond.csv"); os.makedirs(os.path.dirname(dest), exist_ok=True)
    open(dest, "wb").write(r.content)
    rows = list(csv.DictReader(io.StringIO(r.text)))
    outp = os.path.join(DOCS, "gpqa_diamond.jsonl.zst"); grams = set(); ntok = nb = 0
    sha = "sha256:" + hashlib.sha256(r.content).hexdigest()
    with open(outp, "wb") as fo, zstandard.ZstdCompressor(level=10).stream_writer(fo) as w:
        for i, x in enumerate(rows):
            text = j(x.get("Question"), x.get("Correct Answer"), x.get("Incorrect Answer 1"), x.get("Incorrect Answer 2"), x.get("Incorrect Answer 3"), x.get("Explanation"))
            doc = {"id": f"gpqa_diamond/test/{i}", "text": text, "source": "decon:gpqa_diamond", "added": NOW, "created": NOW,
                   "metadata": {"bench": "gpqa_diamond", "split": "test", "hf_repo": GPQA_CSV, "revision": sha}}
            w.write((json.dumps(doc) + "\n").encode()); nb += len(text.encode()); g, k = ngram_hashes(text); grams |= g; ntok += k
    return dict(bench="gpqa_diamond", repo=GPQA_CSV, revision=sha, license="CC-BY-4.0 (GPQA)", items=len(rows), text_bytes=nb,
                zst_bytes=os.path.getsize(outp), splits={"test": len(rows)}, configs=["diamond"], tokens=ntok, unique_13grams=len(grams),
                group="proxy-suite"), grams

def slug(s): return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:70]
def hf_repo_of(u):
    m = re.search(r"huggingface\.co/datasets/([^/\s?#]+/[^/\s?#]+)", u) or re.fullmatch(r"([\w.-]+/[\w.-]+)", u.strip())
    return m.group(1) if m else None

def registry():
    db = sqlite3.connect(DB, uri=True)
    rows = db.execute("""select b.id,b.name,ifnull(b.version,''),ifnull(b.hf_dataset_id,''),ifnull(i.headline,0),
      (select count(*) from eval_results e where e.benchmark_id=b.id),
      (select group_concat(url,' ') from benchmark_links l where l.benchmark_id=b.id and kind='dataset')
      from benchmarks b left join benchmark_info i on i.benchmark_id=b.id
      where i.headline=1 or b.id in (select benchmark_id from eval_results)""").fetchall()
    h = sum(1 for r in rows if r[4] == 1); e = sum(1 for r in rows if r[5] > 0)
    print(f"registry candidates: {len(rows)} (headline={h}, with eval_results={e}, both={sum(1 for r in rows if r[4]==1 and r[5]>0)})")
    return rows

def main():
    only = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else None
    os.makedirs(RAW, exist_ok=True)
    rows = registry()
    manifest, skipped, union = [], [], set()
    jobs = [(k, v["repo"], v.get("fmt"), v.get("configs"), v.get("splits"), {"group": "proxy-suite"}) for k, v in CUR.items()]
    seen = {v["repo"] for v in CUR.values()}; nolink = 0; nreg = 0; reg_hit = 0
    for bid, name, ver, hid, head, ne, links in rows:
        repos = []
        for u in [hid] + (links or "").split():
            r = hf_repo_of(u) if u else None
            if r and r not in repos: repos.append(r)
        if not repos:
            nolink += 1
            skipped.append(dict(bench=name + (" v" + ver if ver else ""), registry_id=bid, headline=head, n_eval_results=ne, reason="no public HF dataset link in registry")); continue
        for r in repos[:2]:
            if r in seen: reg_hit += 1; continue
            seen.add(r); nreg += 1
            jobs.append((slug(r), r, None, None, None, {"group": "registry", "registry_id": bid, "registry_name": name, "headline": head, "n_eval_results": ne}))
    print(f"jobs: {len(jobs)+1} = gpqa + {len(CUR)} proxy + {nreg} registry repos; registry benches w/o HF link: {nolink}; already covered by proxy repos: {reg_hit}")
    pp = os.path.join(HERE, "MANIFEST.partial.json")
    done = {m["bench"]: m for m in json.load(open(pp))} if os.path.exists(pp) and "--resume" in sys.argv else {}
    todo = [("gpqa_diamond", None)] + [(jb[0], jb) for jb in jobs]
    for name, jb in todo:
        if only and name not in only: continue
        t0 = time.time()
        if name in done and os.path.exists(os.path.join(DOCS, name + ".jsonl.zst")):
            manifest.append(done[name]); print("RESUME", name); continue
        try: res, err = gpqa() if jb is None else build(*jb)
        except Exception as e: res, err = None, f"error: {type(e).__name__}: {str(e)[:150]}"
        if res is None:
            print(f"SKIP {name}: {err}", flush=True)
            skipped.append(dict(bench=name, repo=jb[1] if jb else GPQA_CSV, reason=err, group=jb[5]["group"] if jb else "proxy-suite")); continue
        manifest.append(res); union |= err
        json.dump(manifest, open(os.path.join(HERE, "MANIFEST.partial.json"), "w"), indent=1)
        print(f"OK {name}: {res['items']} items, {res['unique_13grams']} 13g, {res['zst_bytes']//1024}KB, {time.time()-t0:.0f}s", flush=True)
    if only:
        mp, sp_ = os.path.join(HERE, "MANIFEST.json"), os.path.join(HERE, "skipped.json")
        old = json.load(open(mp)); osk = json.load(open(sp_))
        names = {m["bench"] for m in manifest}
        manifest = [m for m in old if m["bench"] not in names] + manifest
        skipped = [x for x in osk if x["bench"] not in only] + [x for x in skipped if x["bench"] in only]
        json.dump(manifest, open(mp, "w"), indent=1); json.dump(skipped, open(sp_, "w"), indent=1)
    if not only:
        json.dump(manifest, open(os.path.join(HERE, "MANIFEST.json"), "w"), indent=1)
        json.dump(skipped, open(os.path.join(HERE, "skipped.json"), "w"), indent=1)
        json.dump(dict(norm="lowercase; tokens = regex [^\\W_]+ (unicode alnum runs, punctuation stripped); 13-gram = 13 consecutive tokens; items with <13 tokens give 0",
                       per_bench={m["bench"]: dict(items=m["items"], tokens=m["tokens"], unique_13grams=m["unique_13grams"]) for m in manifest},
                       union_unique_13grams=len(union)), open(os.path.join(HERE, "ngrams13.json"), "w"), indent=1)
    print("manifest", len(manifest), "skipped", len(skipped), "raw MB", raw_used >> 20)

def finalize():
    man = json.load(open(os.path.join(HERE, "MANIFEST.json"))); union = set(); per = {}
    for m in man:
        g = set(); nt = 0
        with open(os.path.join(DOCS, m["bench"] + ".jsonl.zst"), "rb") as fh:
            for line in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8"):
                a, k = ngram_hashes(json.loads(line)["text"]); g |= a; nt += k
        per[m["bench"]] = dict(items=m["items"], tokens=nt, unique_13grams=len(g)); union |= g
    json.dump(dict(norm="lowercase; tokens = regex [^\\W_]+ (unicode alnum runs, punctuation stripped); 13-gram = 13 consecutive tokens; items with <13 tokens give 0",
                   per_bench=per, union_unique_13grams=len(union)), open(os.path.join(HERE, "ngrams13.json"), "w"), indent=1)
    print("finalized", len(per), "union 13g", len(union))

if __name__ == "__main__": finalize() if "--finalize" in sys.argv else main()
