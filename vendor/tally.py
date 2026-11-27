import sys,glob,json,collections
from compression import zstd
for d in sys.argv[1:]:
    c=collections.Counter(); ex=None
    for p in sorted(glob.glob(d+"/*")):
        o=zstd.open(p,"rt") if p.endswith(".zst") else open(p)
        for l in o:
            j=json.loads(l); c[j.get("metadata",{}).get("kind","?").split(":")[0]]+=1; ex=ex or j
    print(d,dict(c)); 
    if ex and "-v" in sys.argv[0:0]: pass
