"""Train fastText edu-quality classifiers from FineWeb-Edu Llama3 annotations.
Outputs models/edu_fasttext.bin (labels __label__0..5), models/edu_binary_fasttext.bin (__label__edu/__label__notedu, score>=3),
and ../reports/classifiers_edu.json. Run: .venv/bin/python -I train_edu.py"""
import glob, json, re, hashlib, sys, numpy as np, pyarrow.parquet as pq, fasttext
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, precision_recall_fscore_support
MAXC=5000  # == datamap max_text_length in config
# MUST mirror datamap-rs fasttext_annotator: text.replace("\n"," ")[:max_text_length]; no lowercasing, no other normalisation
def clean(t): return t[:MAXC].replace("\n"," ").replace("\r"," ")
rows=[]
for f in sorted(glob.glob("raw/edu/train-*.parquet")):
    try: pf=pq.ParquetFile(f)
    except Exception as e: print("skip",f,e); continue
    for b in pf.iter_batches(batch_size=5000,columns=["text","score","metadata"]):
        d=b.to_pydict()
        for t,s,m in zip(d["text"],d["score"],d["metadata"]):
            rows.append((m["url"],clean(t),int(s)))
    print(f,len(rows),flush=True)
def split(url): return int(hashlib.md5(url.encode()).hexdigest(),16)%100
tr=[r for r in rows if split(r[0])<90]; te=[r for r in rows if split(r[0])>=90]  # split by url hash -> no leakage
print("train",len(tr),"test",len(te))
def dump(path,data,fn):
    with open(path,"w") as f:
        for _,t,s in data: f.write(f"{fn(s)} {t}\n")
dump("raw/edu_train.txt",tr,lambda s:f"__label__{s}")
dump("raw/edu_train_bin.txt",tr,lambda s:"__label__edu" if s>=3 else "__label__notedu")
HP=dict(dim=96,wordNgrams=2,epoch=5,lr=0.1,minCount=3,bucket=2000000,loss="softmax",thread=8,minn=0,maxn=0)
m=fasttext.train_supervised("raw/edu_train.txt",**HP); m.save_model("models/edu_fasttext.bin")
mb=fasttext.train_supervised("raw/edu_train_bin.txt",**HP); mb.save_model("models/edu_binary_fasttext.bin")
ytrue=np.array([s for _,_,s in te]); texts=[t for _,t,_ in te]
labs,probs=m.predict(texts,k=6)
P=np.zeros((len(te),6))
for i,(l,p) in enumerate(zip(labs,probs)):
    for a,b in zip(l,p): P[i,int(a[9:])]=b
pred=P.argmax(1); exp=P@np.arange(6)
res={"n_train":len(tr),"n_test":len(te),"hyperparams":HP,"test_score_dist":np.bincount(ytrue,minlength=6).tolist(),
 "bucket_accuracy":accuracy_score(ytrue,pred),"bucket_macro_f1":f1_score(ytrue,pred,average="macro"),
 "bucket_report":classification_report(ytrue,pred,output_dict=True,zero_division=0),
 "confusion_rows_true_cols_pred":confusion_matrix(ytrue,pred,labels=range(6)).tolist(),
 "spearman_expected_score_vs_int_score":spearmanr(exp,ytrue).statistic}
yb=(ytrue>=3)
for name,pb in [("from_6class_P(>=3)>0.5",P[:,3:].sum(1)),]:
    p,r,f,_=precision_recall_fscore_support(yb,pb>0.5,average="binary"); res["binary_"+name]=dict(precision=p,recall=r,f1=f)
l2,p2=mb.predict(texts,k=2); pe=np.array([dict(zip(a,b)).get("__label__edu",0) for a,b in zip(l2,p2)])
p,r,f,_=precision_recall_fscore_support(yb,pe>0.5,average="binary"); res["binary_model_thr0.5"]=dict(precision=p,recall=r,f1=f)
best=max(((precision_recall_fscore_support(yb,pe>t,average="binary")[2],t) for t in np.arange(0.1,0.9,0.05)))
res["binary_model_best_f1_threshold"]=dict(f1=best[0],threshold=round(float(best[1]),2))
res["spearman_binary_model_p_edu_vs_int_score"]=spearmanr(pe,ytrue).statistic
res["published_fineweb_edu_classifier"]=dict(note="Snowflake-arctic-embed-m + regression head; holdout 46,867 Llama3 samples (model card)",accuracy=0.71,macro_f1=0.50,binary_thr3_f1=0.82)
json.dump(res,open("../reports/classifiers_edu.json","w"),indent=1)
print(json.dumps({k:v for k,v in res.items() if k not in("bucket_report","confusion_rows_true_cols_pred")},indent=1))
print(classification_report(ytrue,pred,zero_division=0))
