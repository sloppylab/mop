import random, json, hashlib
from compression import zstd
random.seed(7)
W=[w.strip().lower() for w in open('/usr/share/dict/words') if w.strip().isalpha() and 3<=len(w.strip())<=10]
random.shuffle(W); W=W[:20000]
STOP="the of and to a in is that it was for on are as with his they at be this from have or by one had not but what all were when we there can an your which their said if do will each about how up out them then she many some so these would other into has more her two like him see time could no make than first been its who now people my made over did down only way find use may water long little very after words called just where most know".split()
def sent():
    n=random.randint(8,18); ws=[]
    for _ in range(n): ws.append(random.choice(STOP) if random.random()<0.45 else random.choice(W))
    s=" ".join(ws); return s[0].upper()+s[1:]+"."
def para(): return " ".join(sent() for _ in range(random.randint(3,6)))
def doc(): return "\n\n".join(para() for _ in range(random.randint(3,7)))
def mk(i,text,kind):
    return {"id":f"smoke-{i:05d}","text":text,"source":"smoke","added":"2026-11-26T00:00:00Z","created":"2026-11-01T00:00:00Z",
            "metadata":{"warc_url":f"https://example{i%97}.org/page/{i}","kind":kind}}
docs=[]; base=[]
for i in range(1400):
    t=doc(); base.append(t); docs.append((t,"unique"))
# exact dups
for k in random.sample(range(1400),200): docs.append((base[k],"exact_dup_of:%d"%k))
# near dups: ~3% of words replaced
for k in random.sample(range(1400),200):
    ws=base[k].split(" ")
    for j in random.sample(range(len(ws)),max(2,len(ws)//40)): ws[j]=random.choice(W)
    docs.append((" ".join(ws),"near_dup_of:%d"%k))
# eval-contaminated: embed eval passages inside other docs
eval_texts=[para()+" "+para() for _ in range(30)]
for e in eval_texts[:20]: docs.append((doc()+"\n\n"+e+"\n\n"+doc(),"contaminated"))
# junk
for _ in range(20): docs.append(("buy now!!! "*random.randint(1,3),"junk_short"))
for _ in range(30): docs.append(("\n".join(["Click here ..."]*40),"junk_repeat"))
for _ in range(20): docs.append((" ".join("#$%^&*{}[]<>|~"[random.randrange(14)]*random.randint(1,4) for _ in range(300)),"junk_symbols"))
for _ in range(15): docs.append((" ".join(random.choice(["der","die","und","nicht","ist","ein","Haus","Strasse","schön","wir","sind","das","mit"]) for _ in range(150)),"non_english"))
for _ in range(15): docs.append((" ".join(random.choice(["le","la","et","pas","est","une","maison","rue","très","nous","sommes","avec","des"]) for _ in range(150)),"non_english"))
random.shuffle(docs)
import os
out="/Users/rumata/disk/sloppylab/mop/data/smoke/documents"
n=len(docs); shards=4
for s in range(shards):
    with zstd.open(f"{out}/part-{s:03d}.jsonl.zst","wt") as f:
        for i in range(s,n,shards): f.write(json.dumps(mk(i,*docs[i]))+"\n")
with open("/Users/rumata/disk/sloppylab/mop/decon/smoke/eval.jsonl","w") as f:
    for i,e in enumerate(eval_texts): f.write(json.dumps({"id":f"eval-{i}","text":e,"source":"smoke-eval"})+"\n")
print(n,"docs")
