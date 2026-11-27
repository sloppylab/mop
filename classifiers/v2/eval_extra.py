import numpy as np,pickle,json,fasttext,collections
from sklearn.metrics import roc_auc_score
from common import *
D=targets(load()); z=np.load('work/emb_cache.npz'); C=dict(zip(z['ids'],z['E']))
te=[o for o in D if o['split']=='test' and not o['run'].startswith('gen')]
rng=np.random.default_rng(0); out={}
def boot(y,s,f,n=300):
    y=np.asarray(y);s=np.asarray(s);r=[]
    for _ in range(n):
        i=rng.integers(0,len(y),len(y))
        if len(set(y[i]))<2: continue
        r.append(f(y[i],s[i]))
    return [float(np.percentile(r,2.5)),float(np.percentile(r,97.5))]
X=np.stack([C[o['id']] for o in te])
cnt=collections.Counter(('en' if o['lang']=='en' else 'other') for o in te); out['test_lang']=dict(cnt)
for name,key,pk in [('edu3','t_edu3','edu3'),('llm','t_llm','llm'),('boil','t_boil','boil')]:
    m=pickle.load(open(f'models/emb_head_{pk}.pkl','rb')); s=m.decision_function(X)
    ft=fasttext.load_model(f'models/ft_{pk}.ftz'); lab={'edu3':'edu','llm':'llm','boil':'boil'}[name]
    sf=np.array([dict((l[9:],p) for p,l in ft.f.predict(prep(o['text'])+'\n',-1,0.0,'strict')).get(lab,0) for o in te])
    idx=np.array([i for i,o in enumerate(te) if o[key] is not None]); y=np.array([te[i][key] for i in idx])
    for mn,sc in [('emb',s),('ftz',sf)]:
        r=dict(auroc=float(roc_auc_score(y,sc[idx])),auroc_ci95=boot(y,sc[idx],roc_auc_score))
        for g in ('en','other'):
            ii=[j for j,i in enumerate(idx) if (te[i]['lang']=='en')==(g=='en')]
            yy=y[ii]; r[g]=dict(n=len(ii),npos=int(yy.sum()),auroc=float(roc_auc_score(yy,sc[idx][ii])) if len(set(yy))>1 else None)
        out[f'{name}_{mn}']=r
# v1 aigen as llm predictor CI, v1 edu
v=[o for o in te if o['v1'] and o['t_llm'] is not None]
out['llm_v1_aigen']=dict(auroc=float(roc_auc_score([o['t_llm'] for o in v],[o['v1']['aigen'] for o in v])),n=len(v))
v=[o for o in te if o['v1'] and o['t_edu3'] is not None]
out['edu3_v1_binary']=dict(auroc=float(roc_auc_score([o['t_edu3'] for o in v],[o['v1']['edu'] for o in v])),auroc_ci95=boot([o['t_edu3'] for o in v],[o['v1']['edu'] for o in v],roc_auc_score),n=len(v))
json.dump(out,open('work/extra.json','w'),indent=1); print(json.dumps(out,indent=0))
