# net.py on the graphics card: shapes stay on the CPU, sound and weights on the card; batches with masks
import torch,net,numpy as np,json,math,unicodedata
from net import Net,A
C=torch.device('cuda'); torch.backends.cuda.matmul.allow_tf32=True
_run=net.run
def up(t): return t.to(C) if torch.is_tensor(t) and t.is_floating_point() and t.device.type=='cpu' else t
def run(op,x,a,no):
    if op=='Constant': return up(_run(op,x,a,no))
    if any(torch.is_tensor(t) and t.device.type=='cuda' for t in x):
        if op in('Reshape','Slice','Pad','Unsqueeze','Squeeze','ReduceSum','Split','Expand','Tile','Clip'): pass
        else: x=[t.to(C) if torch.is_tensor(t) else t for t in x]
        if op=='Expand': return x[0]*torch.ones(net.ints(x[1]),dtype=x[0].dtype,device=C) if x[0].dtype!=torch.bool else _run(op,x,a,no)
    r=_run(op,x,a,no)
    return up(r) if torch.is_tensor(r) else r
net.run=run
COND='/vector_estimator/Slice_1_output_0'; UNC='/vector_estimator/Slice_2_output_0'
class GNet(Net):
    def __init__(s,n):
        super().__init__(n); s.w={k:up(v) for k,v in s.w.items()}
    def many(s,keys,**kw):
        o=s.outs; s.outs=o+keys; e=dict(kw); g=lambda k:None if k=='' else (e[k] if k in e else s.w[k])
        try:
            for i,(op,ins,outs,a) in enumerate(s.nodes):
                r=net.run(op,[g(k) for k in ins],a,len(outs)); r=r if isinstance(r,(list,tuple)) else [r]
                for k,v in zip(outs,r): e[k]=v
                for k in ins:
                    if s.last.get(k)==i and k in e and k not in s.outs: del e[k]
        finally: s.outs=o
        return [e[k] for k in keys]
class GVoice:
    def __init__(s): s.d,s.t,s.v,s.o=[GNet(n) for n in('duration_predictor','text_encoder','vector_estimator','vocoder')]; s.idx=json.load(open(A+'unicode_indexer.json'))
    def ids(s,texts,lang='en'):
        r=[[s.idx[ord(c)] for c in f'<{lang}>'+unicodedata.normalize('NFKD',t)+f'</{lang}>'] for t in texts]; n=max(map(len,r)); i=torch.zeros(len(r),n,dtype=torch.long); m=torch.zeros(len(r),1,n)
        for k,q in enumerate(r): i[k,:len(q)]=torch.tensor(q); m[k,:,:len(q)]=1
        return i.to(C),m.to(C)
    def secs(s,texts,dp):
        i,m=s.ids(texts); return s.d(text_ids=i,style_dp=dp.to(C).expand(len(texts),-1,-1),text_mask=m).reshape(-1)/1.05
    def lmask(s,secs):
        n=[math.ceil(float(q)*44100/3072) for q in secs]; m=torch.zeros(len(n),1,max(n))
        for k,q in enumerate(n): m[k,:,:q]=1
        return m.to(C)
    def flow(s,x,t,emb,ttl,m,lm): # the model's own direction at time t (0..1), without guidance
        return s.v.many([COND],noisy_latent=x,text_emb=emb,style_ttl=ttl,text_mask=m,latent_mask=lm,current_step=t,total_step=torch.ones_like(t))[0]
    def latent(s,texts,ttl,secs,steps=8,seed=1):
        i,m=s.ids(texts); ttl=ttl.to(C).expand(len(texts),-1,-1); emb=s.t(text_ids=i,style_ttl=ttl,text_mask=m); lm=s.lmask(secs)
        g=torch.Generator().manual_seed(seed); x=torch.randn(len(texts),144,lm.shape[2],generator=g).to(C)*lm
        for k in range(steps): x=s.v(noisy_latent=x,text_emb=emb,style_ttl=ttl,text_mask=m,latent_mask=lm,current_step=torch.full((len(texts),),float(k),device=C),total_step=torch.full((len(texts),),float(steps),device=C))
        return x,lm
    def audio(s,x): return s.o(latent=x).reshape(x.shape[0],-1)
def style(n):
    j=json.load(open(A+n+'.json')); return torch.tensor(j['style_ttl']['data']),torch.tensor(j['style_dp']['data'])
