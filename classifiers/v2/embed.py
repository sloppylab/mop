"""Embed docs with multilingual-e5-small (int8 ONNX, CPU). Caches by doc id in work/emb_cache.npz."""
import onnxruntime as ort,numpy as np,json,os,time,sys
from tokenizers import Tokenizer
from common import *
MD='emb/e5s'; MAXLEN=int(os.environ.get('MAXLEN',512))
tok=Tokenizer.from_file(f'{MD}/tokenizer.json'); tok.enable_truncation(MAXLEN); tok.enable_padding(pad_id=1,pad_token='<pad>')
so=ort.SessionOptions(); so.intra_op_num_threads=int(os.environ.get('THREADS',10))
sess=ort.InferenceSession(f'{MD}/onnx/model_int8.onnx',so,providers=['CPUExecutionProvider'])
names=[i.name for i in sess.get_inputs()]
def embed(texts,bs=16):
    enc_all=[tok.encode('query: '+prep(t)) for t in texts]
    order=np.argsort([len(e.ids) for e in enc_all]); out=np.zeros((len(texts),384),np.float32); ntok=0
    for i in range(0,len(texts),bs):
        idx=order[i:i+bs]; L=max(len(enc_all[j].ids) for j in idx)
        ids=np.ones((len(idx),L),np.int64); am=np.zeros((len(idx),L),np.int64)
        for r,j in enumerate(idx):
            n=len(enc_all[j].ids); ids[r,:n]=enc_all[j].ids; am[r,:n]=1; ntok+=n
        feed={'input_ids':ids,'attention_mask':am}
        if 'token_type_ids' in names: feed['token_type_ids']=np.zeros_like(ids)
        h=sess.run(None,feed)[0]; m=am[...,None]; e=(h*m).sum(1)/m.sum(1); e/=np.linalg.norm(e,axis=1,keepdims=True)
        out[idx]=e
    return out,ntok
if __name__=='__main__':
    D=load(); C={}
    if os.path.exists('work/emb_cache.npz'):
        z=np.load('work/emb_cache.npz'); C=dict(zip(z['ids'],z['E']))
    todo=[o for o in D if o['id'] not in C]; print('to embed',len(todo),'cached',len(C))
    t=time.time(); 
    if todo:
        E,ntok=embed([o['text'] for o in todo]); dt=time.time()-t
        for o,e in zip(todo,E): C[o['id']]=e
        st=dict(n=len(todo),sec=dt,docs_per_s=len(todo)/dt,tok_per_s=ntok/dt,mean_tok=ntok/len(todo),maxlen=MAXLEN,threads=so.intra_op_num_threads)
        print(st); json.dump(st,open('work/emb_throughput.json','w'))
    np.savez('work/emb_cache.npz',ids=np.array(list(C)),E=np.stack(list(C.values())))
