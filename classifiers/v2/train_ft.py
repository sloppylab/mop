import fasttext,numpy as np,json,os,sys,random,itertools
from common import *
D=targets(load()); os.makedirs('work',exist_ok=True); os.makedirs('models',exist_ok=True)
tr=[o for o in D if o['split']=='train']; te=[o for o in D if o['split']=='test']
# inner validation (by domain hash again, 25% of train) for hyperparameter choice
def inner(o): return int(__import__('hashlib').md5(('v'+o['dom']).encode()).hexdigest(),16)%4==0
CFG=[dict(dim=50,wordNgrams=2,epoch=25,lr=0.2,minCount=2,bucket=200000),
     dict(dim=50,wordNgrams=1,epoch=25,lr=0.2,minCount=2,bucket=200000),
     dict(dim=50,wordNgrams=2,epoch=25,lr=0.2,minCount=2,bucket=200000,minn=2,maxn=4),
     dict(dim=50,wordNgrams=1,epoch=25,lr=0.2,minCount=2,bucket=200000,minn=2,maxn=4)]
def wr(docs,key,path,lab):
    n=0
    with open(path,'w',encoding='utf8') as f:
        for o in docs:
            v=o[key]
            if v is None: continue
            f.write(f"__label__{lab(v)} {prep(o['text'])}\n"); n+=1
    return n
LAB={'edu6':('t_edu',lambda v:str(int(v))),'edu3':('t_edu3',lambda v:'edu' if v else 'notedu'),
     'llm':('t_llm',lambda v:'llm' if v else 'human'),'boil':('t_boil',lambda v:'boil' if v else 'clean')}
def fit(docs,name,cfg,tag='x'):
    key,lab=LAB[name]; p=f'work/{name}_{tag}.txt'; n=wr(docs,key,p,lab)
    m=fasttext.train_supervised(p,loss='softmax',thread=1,seed=1,verbose=0,**cfg); return m,p
def score(m,docs,name):
    key,lab=LAB[name]; pos={'edu6':None,'edu3':'edu','llm':'llm','boil':'boil'}[name]
    out=[]
    for o in docs:
        d={l[9:]:p for p,l in m.f.predict(prep(o['text'])+'\n',-1,0.0,'strict')}
        if name=='edu6': out.append(sum(int(k)*v for k,v in d.items()))
        else: out.append(d.get(pos,0.0))
    return np.array(out)
def evalm(m,docs,name):
    key=LAB[name][0]; s=score(m,docs,name); idx=[i for i,o in enumerate(docs) if o[key] is not None and not o['run'].startswith('gen')]
    s_=s[idx]; res={}
    if name=='edu6':
        y=[docs[i]['t_edu'] for i in idx]; res['spearman']=spear(s_,y); res['n']=len(y)
        res['edu3']=binmetrics([int(v>=3) for v in y],s_); res['edu2']=binmetrics([int(v>=2) for v in y],s_)
    else:
        res=binmetrics([docs[i][key] for i in idx],s_,llm=(name=='llm'))
        if name=='llm':
            g=[i for i,o in enumerate(docs) if o['run'].startswith('gen')]; res['gen_n']=len(g)
            res['gen_recall_at_thr']=float(np.mean(s[g]>=res['thr'])) if g else None
    return res
R={'sizes':{'train':len(tr),'test':len(te)}}
for name in LAB:
    key=LAB[name][0]
    R['sizes'][name]=dict(train=sum(o[key] is not None for o in tr),test=sum(o[key] is not None and not o['run'].startswith('gen') for o in te),
        train_gen=sum(o[key] is not None and o['run'].startswith('gen') for o in tr))
    itr=[o for o in tr if not inner(o)]; iva=[o for o in tr if inner(o)]; best=None
    for c in CFG:
        m,_=fit(itr,name,c,'inner'); e=evalm(m,iva,name)
        sc=e['spearman'] if name=='edu6' else e.get('auroc',0)
        print(name,c.get('minn'),c['wordNgrams'],round(sc,3),flush=True)
        if best is None or sc>best[0]: best=(sc,c)
    cfg=best[1]; R.setdefault('cfg',{})[name]=cfg
    # learning curve
    lc={}
    for frac in (0.25,0.5,1.0):
        rs=[]
        for seed in ((0,1,2) if frac<1 else (0,)):
            rnd=random.Random(seed); sub=tr[:]; rnd.shuffle(sub); sub=sub[:int(len(sub)*frac)]
            m,_=fit(sub,name,cfg,f'lc'); rs.append(evalm(m,te,name))
        keym='spearman' if name=='edu6' else 'auroc'
        lc[str(frac)]=dict(n_train=len(sub),mean=float(np.mean([r[keym] if keym in r else r['edu3']['auroc'] for r in rs])),
            std=float(np.std([r[keym] if keym in r else r['edu3']['auroc'] for r in rs])),metric=keym,full=rs[0] if frac==1.0 else None)
        print(name,frac,lc[str(frac)]['mean'],flush=True)
    R.setdefault('lc',{})[name]=lc
    m,p=fit(tr,name,cfg,'final'); R.setdefault('heldout',{})[name]=evalm(m,te,name)
    m.save_model(f'models/ft_{name}.bin')
    # quantize
    mq,_=fit(tr,name,cfg,'q'); mq.quantize(input=p,retrain=False,qnorm=True,cutoff=100000) if 'minn' not in cfg else mq.quantize(input=p,retrain=False,qnorm=True,cutoff=100000)
    mq.save_model(f'models/ft_{name}.ftz'); R.setdefault('heldout_ftz',{})[name]=evalm(mq,te,name)
    R.setdefault('size_mb',{})[name]=dict(bin=os.path.getsize(f'models/ft_{name}.bin')/1e6,ftz=os.path.getsize(f'models/ft_{name}.ftz')/1e6)
    print(name,json.dumps(R['heldout'][name])[:400],'\nFTZ',json.dumps(R['heldout_ftz'][name])[:300],flush=True)
# v1 on same held-out
def v1m():
    r={}; ev=[o for o in te if o['v1'] and not o['run'].startswith('gen')]
    ev_edu=[o for o in ev if o['t_edu'] is not None]
    e6=np.array([sum(int(k[9:])*v for k,v in o['v1']['edu6'].items()) for o in ev_edu]); y=[o['t_edu'] for o in ev_edu]
    r['edu6_expected']=dict(n=len(y),spearman=spear(e6,y),edu3=binmetrics([int(v>=3) for v in y],e6))
    r['edu_binary']=dict(spearman=spear([o['v1']['edu'] for o in ev_edu],y),edu3=binmetrics([int(v>=3) for v in y],[o['v1']['edu'] for o in ev_edu]))
    el=[o for o in ev if o['t_llm'] is not None]
    r['aigen']=binmetrics([o['t_llm'] for o in el],[o['v1']['aigen'] for o in el],llm=True)
    return r
R['v1_heldout']=v1m()
json.dump(R,open('work/ft_results.json','w'),indent=1)
