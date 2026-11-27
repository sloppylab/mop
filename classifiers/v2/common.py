import json,numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score,precision_recall_curve
def load():
    return [json.loads(l) for l in open('data/docs.jsonl',encoding='utf8')]
def prep(t): return t.replace('\n',' ')[:5000]
def targets(D):
    """per-doc dict of target->value (None = not applicable)"""
    for o in D:
        o['t_edu']=o['edu']                                   # 0-5 regression (None for gen docs)
        o['t_edu3']=None if o['edu'] is None else int(o['edu']>=3)
        o['t_llm']=None if o['llm'] is None or o['llm']==3 else int(o['llm']>=4)
        o['t_boil']=None if o['boil'] is None else int(o['boil'])
    return D
def bestf1(y,s):
    p,r,t=precision_recall_curve(y,s); f=2*p*r/np.maximum(p+r,1e-9); i=int(np.nanargmax(f[:-1])); return float(f[i]),float(t[i])
def prec_at_recall(y,s,rec=0.5):
    p,r,t=precision_recall_curve(y,s); m=r>=rec; return float(p[m].max()) if m.any() else float('nan')
def binmetrics(y,s,llm=False):
    y=np.asarray(y);s=np.asarray(s,float)
    if len(set(y))<2: return dict(n=len(y),npos=int(y.sum()))
    f,t=bestf1(y,s)
    d=dict(n=int(len(y)),npos=int(y.sum()),auroc=float(roc_auc_score(y,s)),f1=f,thr=t,spearman=float(spearmanr(s,y)[0]))
    if llm: d['p_at_r50']=prec_at_recall(y,s)
    return d
def spear(a,b): return float(spearmanr(a,b)[0])
