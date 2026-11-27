"""Sample RAID train.csv (11.8GB, sorted by attack then domain) via HTTP range requests at spread offsets; keep attack=='none'.
Writes raw/raid_sample.jsonl. Usage: prep_raid_stream.py N_CHUNKS CHUNK_BYTES CAP_PER_MODEL_DOMAIN"""
import sys, io, re, json, collections, urllib.request, pandas as pd
REV="865cac74188466cb0c3b7574a10204007b57a459"
URL=f"https://huggingface.co/datasets/liamdugan/raid/resolve/{REV}/train.csv"
N,CB,cap=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]); SIZE=11779491051
U=r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
start=re.compile(r"\n("+U+","+U+","+U+r"),")
HDR="id,adv_source_id,source_id,model,decoding,repetition_penalty,attack,domain,title,prompt,generation\n"
cnt=collections.Counter(); out=open("raw/raid_sample.jsonl","w")
for i in range(N):
    off=int((i+0.5)*820_000_000/N)  # non-adversarial (attack=none) rows occupy the first ~800MB
    req=urllib.request.Request(URL,headers={"Range":f"bytes={off}-{off+CB}"})
    t=None
    for _ in range(5):
        try: t=urllib.request.urlopen(req,timeout=120).read().decode("utf8","ignore"); break
        except Exception as e: print("retry",i,type(e).__name__,flush=True)
    if t is None: continue
    ms=[m.start() for m in start.finditer(t)]
    if len(ms)<2: continue
    t=t[ms[0]+1:ms[-1]+1]
    try: df=pd.read_csv(io.StringIO(HDR+t),dtype=str,on_bad_lines="skip",engine="python")
    except Exception as e: print("skip",i,e); continue
    df=df[df["attack"]=="none"]
    for row in df.itertuples():
        key=(row.model,row.domain)
        if cnt[key]>=cap or not isinstance(row.generation,str): continue
        cnt[key]+=1
        out.write(json.dumps({"model":row.model,"domain":row.domain,"source_id":row.source_id,"text":row.generation})+"\n")
    print(i,len(cnt),sum(cnt.values()),flush=True)
print(sorted(cnt.items()))
