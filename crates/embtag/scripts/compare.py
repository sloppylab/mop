"""Compare embtag attribute file with py_ref.py json. python3 compare.py ATTR.jsonl.zst REF.json"""
import sys,json,io,subprocess
ref=json.load(open(sys.argv[2]))['scores']
rows=[json.loads(l) for l in subprocess.run(['zstd','-dc',sys.argv[1]],capture_output=True,check=True).stdout.decode().splitlines()]
assert len(rows)==len(ref) and all(r['id'] in ref for r in rows),'id mismatch'
for k in ('e5_edu','e5_llm_likely','e5_boilerplate'):
    d=[abs(r['attributes'][k]-ref[r['id']][k]) for r in rows]; print(k,'n',len(d),'max_abs_diff %.2e'%max(d),'mean %.2e'%(sum(d)/len(d)))
