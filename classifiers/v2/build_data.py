"""Join LLM labels with doc texts; write data/docs.jsonl (id,text,url,lang,split,labels,v1)."""
import zstandard,json,io,glob,hashlib,os,sys
from urllib.parse import urlparse
R='/Users/rumata/disk/sloppylab/mop/'
def rd(p):
    with open(p,'rb') as f:
        for l in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f),encoding='utf8'):
            if l.strip(): yield json.loads(l)
def rdj(p):
    for l in open(p,encoding='utf8'):
        try: yield json.loads(l)
        except Exception: pass
lab={}
for run in ['slice_en_all','slice_raw_all']:
    for p in sorted(glob.glob(f'/Users/rumata/disk/sloppylab/tattle/out/attributes/{run}/*')):
        if p.endswith('.partial.jsonl'):
            for d in rdj(p):
                a=d.get('attributes')
                if a and 'edu' in a and 'error' not in d:
                    lab[d['id']]=dict(edu=a['edu'],dens=a.get('info_density'),llm=a['llm_likelihood'],boil=bool(a['is_boilerplate']),run=run)
        else:
            for d in rd(p):
                a=d['attributes']; lab[d['id']]=dict(edu=a['llm_edu'],dens=a['llm_info_density'],llm=a['llm_llm_likelihood'],boil=bool(a['llm_is_boilerplate']),run=run)
print('labels',len(lab),{r:sum(1 for v in lab.values() if v['run']==r) for r in ['slice_en_all','slice_raw_all']})
def dom(u):
    h=(urlparse(u).hostname or u).lower()
    if h.startswith('www.'): h=h[4:]
    return '.'.join(h.split('.')[-2:]) if h.count('.')>=1 else h
def split(d): return 'test' if int(hashlib.md5(d.encode()).hexdigest(),16)%5==0 else 'train'
v1={}
for p in glob.glob(R+'data/slice/s4_cls/step_final/*.jsonl.zst'):
    for d in rd(p):
        m=d['metadata']; v1[d['id']]=dict(edu=m.get('edu',{}).get('__label__edu'),edu6=m.get('edu6'),aigen=m.get('aigen',{}).get('__label__machine'))
out=[];seen=set()
for p in glob.glob(R+'data/dolma/cc_raw/documents/*.jsonl.zst'):
    for d in rd(p):
        if d['id'] in lab and d['id'] not in seen:
            seen.add(d['id']); u=d['metadata'].get('url','')
            o=dict(id=d['id'],text=d['text'],url=u,lang=d['metadata'].get('lang'),dom=dom(u),**lab[d['id']])
            o['split']=split(o['dom']); o['v1']=v1.get(d['id']); out.append(o)
print('joined',len(out),'missing text',len(lab)-len(out))
# gen_pilot: machine texts, grouped with the domain of the real doc they imitate
realdom={o['id']:o['dom'] for o in out}
for p in glob.glob('/Users/rumata/disk/sloppylab/tattle/gen_pilot/*.jsonl.zst'):
    for d in rd(p):
        rid=d['metadata']['real_doc_id']; dm=realdom.get(rid,'gen:'+rid)
        out.append(dict(id=d['id'],text=d['text'],url='',lang='en',dom=dm,edu=None,dens=None,llm=5,boil=None,run='gen_pilot:'+d['source'],split=split(dm),v1=None))
os.makedirs('data',exist_ok=True)
with open('data/docs.jsonl','w') as f:
    for o in out: f.write(json.dumps(o,ensure_ascii=False)+'\n')
print('total',len(out),'gen',sum(o['run'].startswith('gen') for o in out))
