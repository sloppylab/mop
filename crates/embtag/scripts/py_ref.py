"""Python reference for embtag: imports the real classifiers/v2/embed.py pipeline and heads.
Run from classifiers/v2:  .venv/bin/python -I ../../crates/embtag/scripts/py_ref.py DOCS.jsonl.zst OUT.json [THREADS]
(-I drops cwd from sys.path, so the v2 dir is added explicitly below.)"""
import sys,os,json,time,io
sys.path.insert(0,os.getcwd()); os.environ['THREADS']=sys.argv[3] if len(sys.argv)>3 else '10'; BS=int(sys.argv[4]) if len(sys.argv)>4 else 16
import numpy as np, zstandard as z
_as=np.argsort; np.argsort=lambda a,*k,**kw: _as(a,kind='stable')  # embed.py uses an unstable argsort; stable makes batch composition reproducible (ties by input index, like embtag)
import embed
from common import prep
docs=[json.loads(l) for l in io.TextIOWrapper(z.ZstdDecompressor().stream_reader(open(sys.argv[1],'rb')),encoding='utf8')]
H={k:np.load(f'models/emb_head_{n}.npz') for k,n in (('e5_edu','edu6'),('e5_llm_likely','llm'),('e5_boilerplate','boil'))}
embed.embed([d['text'] for d in docs[:16]],BS)  # warm-up
t=time.time(); E,ntok=embed.embed([d['text'] for d in docs],BS); dt=time.time()-t
out={'timing':dict(n=len(docs),sec=dt,docs_per_s=len(docs)/dt,tok_per_s=ntok/dt,tokens=int(ntok),batch=BS,threads=embed.so.intra_op_num_threads),
     'scores':{d['id']:{k:float(E[i].astype(np.float64)@h['w'].astype(np.float64)+h['b'][0]) for k,h in H.items()} for i,d in enumerate(docs)}}
json.dump(out,open(sys.argv[2],'w')); print(out['timing'])
