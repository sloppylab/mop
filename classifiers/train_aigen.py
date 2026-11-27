"""Train fastText human-vs-machine detector from MAGE (apache-2.0).
Held-out generator family (never seen in train/val): llama (MAGE LLaMA 7B-65B). Outputs models/aigen_fasttext.bin
(labels __label__human / __label__machine), ../reports/classifiers_aigen.json. Run: .venv/bin/python -I train_aigen.py"""
import csv, json, hashlib, random, re, sys, collections, numpy as np, fasttext
csv.field_size_limit(10**9)
random.seed(0)
MAXC=5000
def clean(t): return t[:MAXC].replace("\n"," ").replace("\r"," ")
def fam(g):
    g=g.lower()
    for k,v in [("gpt-3.5","openai"),("davinci","openai"),("chatgpt","openai"),("gpt4","openai"),("gpt3","openai"),("gpt2","openai"),
                ("llama","llama"),("13b","llama"),("30b","llama"),("65b","llama"),("7b","llama"),
                ("mistral","mistral"),("opt","opt"),("flan","t5"),("t0_","t5"),("bloom","bloom"),("glm","glm"),
                ("gpt_j","eleuther"),("gpt_neox","eleuther"),("mpt","mpt"),("cohere","cohere")]:
        if k in g: return v
    return "other"
HELD={"llama"}
recs=[]  # dict(text,y,gen,fam,dom,split,src)
# ---- MAGE
HUMAN_ONLY={"hswag","sci_gen","squad","yelp"}  # domains with no machine counterpart -> would leak domain as label
for sp,name in [("train","train"),("val","valid"),("test","test")]:
    r=csv.reader(open(f"raw/mage/{name}.csv",encoding="utf-8-sig",newline="")); next(r)
    for row in r:
        if len(row)!=3: continue
        t,lab,src=row; dom=src.split("_")[0]
        if dom in HUMAN_ONLY: continue
        if src.endswith("_human"): gen="human"
        else: gen=src.split("_machine_")[1].split("_",1)[1] if "_machine_" in src else src
        recs.append(dict(text=clean(t),y=int(lab=="0"),gen=gen,fam="human" if gen=="human" else fam(gen),dom="mage-"+dom,split=sp,ds="mage"))
# RAID sampling abandoned (network): its file is sorted so range sampling gave no human rows; MAGE only.
# MAGE gen strings for continuation look like '13B' etc; fam() handles. fix opt-iml etc fine.
recs=[r for r in recs if len(r["text"].split())>=20]
def balance(rs):
    """per (dataset,domain): sample machine docs (stratified over generators) to equal human count"""
    out=[]; by=collections.defaultdict(list)
    for r in rs: by[r["dom"]].append(r)
    for dom,L in by.items():
        H=[r for r in L if r["y"]==0]; M=[r for r in L if r["y"]==1]
        random.shuffle(M); bg=collections.defaultdict(list)
        for r in M: bg[r["gen"]].append(r)
        sel=[]; gens=list(bg)
        while len(sel)<len(H) and gens:
            for g in list(gens):
                if bg[g]: sel.append(bg[g].pop())
                else: gens.remove(g)
                if len(sel)>=len(H): break
        out+=H+sel
    random.shuffle(out); return out
seen=[r for r in recs if r["fam"] not in HELD]; held=[r for r in recs if r["fam"] in HELD]
tr=balance([r for r in seen if r["split"]=="train"]); va=balance([r for r in seen if r["split"]=="val"]); te=balance([r for r in seen if r["split"]=="test"])
# held-out-generator test: all held-family machine docs (test split of datasets + train split too since never trained on) vs equal number of test-split human docs from the same domains
hm=[r for r in held if r["split"]=="test"]
hum_te=[r for r in recs if r["y"]==0 and r["split"]=="test"]
random.shuffle(hum_te); held_te=hm+hum_te[:len(hm)]
# MAGE ood (unseen domains + unseen generator gpt-4 per MAGE paper)
ood=[]
for row in list(csv.reader(open("raw/mage/test_ood_set_gpt.csv",encoding="utf-8-sig",newline="")))[1:]:
    if len(row)==3: ood.append(dict(text=clean(row[0]),y=int(row[1]=="0"),gen=row[2],fam="ood",dom="mage-ood",split="ood",ds="mage"))
print({k:len(v) for k,v in dict(train=tr,val=va,test=te,held=held_te,ood=ood).items()}, collections.Counter(r["fam"] for r in tr))
def dump(p,rs):
    with open(p,"w") as f:
        for r in rs: f.write(("__label__machine " if r["y"] else "__label__human ")+r["text"]+"\n")
dump("raw/ai_train.txt",tr); dump("raw/ai_val.txt",va)
best=None
for dim,ng,ep,lr in [(64,2,5,0.1),(64,2,10,0.1),(100,3,8,0.1),(100,2,5,0.25)]:
    m=fasttext.train_supervised("raw/ai_train.txt",dim=dim,wordNgrams=ng,epoch=ep,lr=lr,minCount=3,bucket=2000000,thread=8,loss="softmax")
    n,p,_=m.test("raw/ai_val.txt"); print(dim,ng,ep,lr,"val acc",p,flush=True)
    if best is None or p>best[0]: best=(p,m,dict(dim=dim,wordNgrams=ng,epoch=ep,lr=lr,minCount=3,bucket=2000000))
vacc,m,HP=best; m.save_model("models/aigen_fasttext.bin")
def ev(rs,thr=0.5):
    labs,pr=m.predict([r["text"] for r in rs],k=2)
    pm=np.array([dict(zip(a,b)).get("__label__machine",0.0) for a,b in zip(labs,pr)]); y=np.array([r["y"] for r in rs])
    pred=pm>thr
    return pm,y,pred
def summ(rs,name):
    pm,y,pred=ev(rs)
    res=dict(n=len(rs),acc=float((pred==y).mean()),machine_recall=float(pred[y==1].mean()) if (y==1).any() else None,
             human_fpr=float(pred[y==0].mean()) if (y==0).any() else None)
    pg={}
    for g in sorted({r["fam"] for r in rs if r["y"]==1}):
        i=np.array([r["fam"]==g for r in rs])&(y==1); pg[g]=dict(n=int(i.sum()),recall=float(pred[i].mean()))
    res["per_family_recall"]=pg
    pgen={}
    for g in sorted({r["gen"] for r in rs if r["y"]==1}):
        i=np.array([r["gen"]==g for r in rs])&(y==1)
        if i.sum()>=20: pgen[g]=dict(n=int(i.sum()),recall=round(float(pred[i].mean()),3))
    res["per_generator_recall"]=pgen
    pd_={}
    for d in sorted({r["dom"] for r in rs}):
        i=np.array([r["dom"]==d for r in rs]); pd_[d]=dict(n=int(i.sum()),acc=round(float((pred[i]==y[i]).mean()),3))
    res["per_domain_acc"]=pd_
    from sklearn.metrics import roc_auc_score
    if len(set(y))>1: res["auroc"]=float(roc_auc_score(y,pm))
    # threshold for human FPR<=1% on this set
    if (y==0).any(): res["threshold_for_1pct_human_fpr"]=float(np.quantile(pm[y==0],0.99)); res["machine_recall_at_that_threshold"]=float((pm[y==1]>res["threshold_for_1pct_human_fpr"]).mean()) if (y==1).any() else None
    print(name,{k:v for k,v in res.items() if k not in("per_generator_recall","per_domain_acc")},flush=True)
    return res
R=dict(hyperparams=HP,val_acc=vacc,n_train=len(tr),train_human=sum(r["y"]==0 for r in tr),train_families=dict(collections.Counter(r["fam"] for r in tr if r["y"])),
       held_out_families=sorted(HELD),
       test_seen_generators=summ(te,"test"),test_heldout_families=summ(held_te,"held"),test_mage_ood_gpt=summ(ood,"ood"))
# false positives on clearly human pre-2020 text (C4 en, crawled 2019)
import gzip
c4=[]
try:
    for line in gzip.open("raw/c4/c4-train.00000-of-01024.json.gz","rt"):
        d=json.loads(line)
        if len(d["text"].split())>=50: c4.append(d["text"])
        if len(c4)>=20000: break
except EOFError: pass  # truncated download
labs,pr=m.predict([clean(t) for t in c4],k=2)
pm=np.array([dict(zip(a,b)).get("__label__machine",0.0) for a,b in zip(labs,pr)])
R["c4_2019_human"]=dict(n=len(c4),fpr_at_05=float((pm>0.5).mean()),fpr_at_09=float((pm>0.9).mean()),fpr_at_099=float((pm>0.99).mean()),mean_p_machine=float(pm.mean()))
print(R["c4_2019_human"])
json.dump(R,open("../reports/classifiers_aigen.json","w"),indent=1)
