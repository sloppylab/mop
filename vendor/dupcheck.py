import sys,glob,json,collections
from compression import zstd
d,key=sys.argv[1],sys.argv[2]
c=collections.Counter()
for p in glob.glob(d+"/*.zst"):
    for l in zstd.open(p,"rt"):
        j=json.loads(l); k=j["metadata"]["kind"].split(":")[0]; m=j
        for part in key.split("."): m=m.get(part) if isinstance(m,dict) else None
        flag = m is not None and (m.get("cc_idx",0)>0 if "cc_idx" in m else True)
        c[(k,"flagged" if flag else "kept")]+=1
        if "ex" not in c and m: c["ex"]=1; print("example annotation:",m)
for k,v in sorted(c.items(), key=str): 
    if k!="ex": print(k,v)
