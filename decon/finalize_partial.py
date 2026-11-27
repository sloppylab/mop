import sys, os, re, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_decon as B
H = B.HERE
man = json.load(open(os.path.join(H, "MANIFEST.partial.json")))
done = {m["bench"] for m in man}
rows = B.registry()
skipped, jobs = [], [(k, v["repo"]) for k, v in B.CUR.items()]
seen = {v["repo"] for v in B.CUR.values()}
for bid, name, ver, hid, head, ne, links in rows:
    repos = []
    for u in [hid] + (links or "").split():
        r = B.hf_repo_of(u) if u else None
        if r and r not in repos: repos.append(r)
    if not repos:
        skipped.append(dict(bench=name + (" v" + ver if ver else ""), registry_id=bid, headline=head, n_eval_results=ne, reason="no public HF dataset link in registry")); continue
    for r in repos[:2]:
        if r not in seen: seen.add(r); jobs.append((B.slug(r), r))
logskip = {}
for l in open(os.path.join(H, "build.log")):
    m = re.match(r"SKIP (\S+): (.*)", l)
    if m: logskip[m.group(1)] = m.group(2)
for n, r in [("gpqa_diamond", B.GPQA_CSV)] + jobs:
    if n in done: continue
    reason = logskip.get(n, "deferred: not processed before cutoff (slow network)")
    reason = reason.replace("file over size cap", "deferred: size (file >30MB, slow network)")
    skipped.append(dict(bench=n, repo=r, reason=reason))
json.dump(man, open(os.path.join(H, "MANIFEST.json"), "w"), indent=1)
json.dump(skipped, open(os.path.join(H, "skipped.json"), "w"), indent=1)
print(len(man), len(skipped))
