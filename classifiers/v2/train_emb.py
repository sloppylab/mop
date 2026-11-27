import numpy as np,json,random,hashlib,pickle
from sklearn.linear_model import Ridge,LogisticRegression
from common import *
D=targets(load()); z=np.load('work/emb_cache.npz'); C=dict(zip(z['ids'],z['E']))
for o in D: o['x']=C[o['id']]
tr=[o for o in D if o['split']=='train']; te=[o for o in D if o['split']=='test']
def inner(o): return int(hashlib.md5(('v'+o['dom']).encode()).hexdigest(),16)%4==0
KEY={'edu6':'t_edu','edu3':'t_edu3','llm':'t_llm','boil':'t_boil'}
def mk(name,a):
    return Ridge(alpha=a) if name=='edu6' else LogisticRegression(C=a,max_iter=2000)
def fit(docs,name,a):
    d=[o for o in docs if o[KEY[name]] is not None]; X=np.stack([o['x'] for o in d]); y=np.array([o[KEY[name]] for o in d])
    return mk(name,a).fit(X,y)
def sc(m,docs,name):
    X=np.stack([o['x'] for o in docs]); return m.predict(X) if name=='edu6' else m.decision_function(X)
def ev(m,docs,name):
    s=sc(m,docs,name); key=KEY[name]; idx=[i for i,o in enumerate(docs) if o[key] is not None and not o['run'].startswith('gen')]; s_=s[idx]
    if name=='edu6':
        y=[docs[i]['t_edu'] for i in idx]
        return dict(n=len(y),spearman=spear(s_,y),edu3=binmetrics([int(v>=3) for v in y],s_),edu2=binmetrics([int(v>=2) for v in y],s_))
    r=binmetrics([docs[i][key] for i in idx],s_,llm=(name=='llm'))
    if name=='llm':
        g=[i for i,o in enumerate(docs) if o['run'].startswith('gen')]; r['gen_n']=len(g); r['gen_recall_at_thr']=float(np.mean(s[g]>=r['thr'])) if g else None
    return r
R={'heldout':{},'lc':{},'cfg':{}}
itr=[o for o in tr if not inner(o)]; iva=[o for o in tr if inner(o)]
for name in KEY:
    grid=[1,3,10,30,100] if name=='edu6' else [0.3,1,3,10,30,100]
    best=None
    for a in grid:
        e=ev(fit(itr,name,a),iva,name); s_=e['spearman'] if name=='edu6' else e.get('auroc',0)
        if best is None or s_>best[0]: best=(s_,a)
    a=best[1]; R['cfg'][name]=a; lc={}
    for frac in (0.25,0.5,1.0):
        rs=[]
        for seed in ((0,1,2) if frac<1 else (0,)):
            rnd=random.Random(seed); sub=tr[:]; rnd.shuffle(sub); sub=sub[:int(len(sub)*frac)]
            rs.append(ev(fit(sub,name,a),te,name))
        g=(lambda r:r['spearman'] if name=='edu6' else r['auroc'])
        lc[str(frac)]=dict(n_train=len(sub),mean=float(np.mean([g(r) for r in rs])),std=float(np.std([g(r) for r in rs])),metric='spearman' if name=='edu6' else 'auroc')
    R['lc'][name]=lc; m=fit(tr,name,a); R['heldout'][name]=ev(m,te,name)
    pickle.dump(m,open(f'models/emb_head_{name}.pkl','wb'))
    np.savez(f'models/emb_head_{name}.npz',w=np.ravel(m.coef_),b=np.ravel(m.intercept_))   # plain linear head for a Rust port
    print(name,a,json.dumps(R['heldout'][name])[:350],flush=True)
json.dump(R,open('work/emb_results.json','w'),indent=1)
