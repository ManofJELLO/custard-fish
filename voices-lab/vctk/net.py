# Supertonic's models in torch, node by node, so a voice file can be adjusted through them
import onnx,torch,numpy as np,json,math,unicodedata
from onnx import numpy_helper as nh
import torch.nn.functional as F
A=__import__('os').path.expanduser('~/.local/share/fsc/models/supertonic-3/')
DT={1:torch.float32,6:torch.int32,7:torch.int64,9:torch.bool,11:torch.float64}
def at(n): return {a.name:onnx.helper.get_attribute_value(a) for a in n.attribute}
class Net:
    def __init__(s,name):
        g=onnx.load(A+name+'.onnx').graph; s.nodes=[(n.op_type,list(n.input),list(n.output),at(n)) for n in g.node]; s.w={i.name:torch.from_numpy(nh.to_array(i).copy()) for i in g.initializer}; s.outs=[o.name for o in g.output]
        s.last={}
        for i,(o,a,b,c) in enumerate(s.nodes):
            for x in a: s.last[x]=i
    def __call__(s,**kw):
        e=dict(kw)
        g=lambda k:None if k=='' else (e[k] if k in e else s.w[k])
        for i,(op,ins,outs,a) in enumerate(s.nodes):
            r=run(op,[g(k) for k in ins],a,len(outs)); r=r if isinstance(r,(list,tuple)) else [r]
            for k,v in zip(outs,r): e[k]=v
            for k in ins:
                if s.last.get(k)==i and k in e and k not in s.outs: del e[k]
        return e[s.outs[0]]
ints=lambda t:[int(v) for v in t.reshape(-1).tolist()]
def pads(p,n): # onnx begin.. end.. -> torch
    r=[]
    for i in reversed(range(n)): r+=[p[i],p[i+n]]
    return r
def run(op,x,a,no):
    if op=='Constant': return torch.from_numpy(nh.to_array(a['value']).copy()) if 'value' in a else torch.tensor(next(iter(a.values())))
    if op=='Gather':
        ax=a.get('axis',0); d=x[0]; ix=x[1].long(); ix=torch.where(ix<0,ix+d.shape[ax],ix); ax%=d.dim(); r=torch.index_select(d,ax,ix.reshape(-1)); return r.reshape(d.shape[:ax]+ix.shape+d.shape[ax+1:])
    if op=='Transpose': return x[0].permute(a.get('perm',list(range(x[0].dim()))[::-1]))
    if op=='Shape': return torch.tensor(x[0].shape[a.get('start',0):a.get('end',None)],dtype=torch.int64)
    if op=='Unsqueeze':
        ax=ints(x[1]) if len(x)>1 else a['axes']; r=x[0]; n=r.dim()+len(ax)
        for v in sorted(v%n for v in ax): r=r.unsqueeze(v)
        return r
    if op=='Squeeze':
        ax=ints(x[1]) if len(x)>1 and x[1] is not None else a.get('axes'); r=x[0]
        if ax is None: return r.squeeze()
        for v in sorted((v%r.dim() for v in ax),reverse=True): r=r.squeeze(v)
        return r
    if op=='Concat': return torch.cat(x,a['axis'])
    if op=='Reshape':
        sh=ints(x[1]); sh=[x[0].shape[i] if v==0 and not a.get('allowzero') else v for i,v in enumerate(sh)]; return x[0].reshape(sh)
    if op=='ConstantOfShape':
        v=torch.from_numpy(nh.to_array(a['value']).copy()) if 'value' in a else torch.zeros(1); return torch.full(ints(x[0]),v.item(),dtype=v.dtype)
    if op=='Slice':
        d=x[0]; st,en=ints(x[1]),ints(x[2]); ax=ints(x[3]) if len(x)>3 and x[3] is not None else range(len(st)); sp=ints(x[4]) if len(x)>4 and x[4] is not None else [1]*len(st)
        for b,c,k,p in zip(st,en,ax,sp):
            n=d.shape[k]
            if p>0: d=d[(slice(None),)*(k%d.dim())+(slice(b,min(c,n),p),)]
            else:
                b=b+n if b<0 else min(b,n-1); c=max(c+n,-1) if c<0 else c; d=d.index_select(k,torch.arange(b,c,p))
        return d
    if op=='Pad':
        p=ints(x[1]) if len(x)>1 else a['pads']; md=a.get('mode',b'constant').decode(); d=x[0]; n=d.dim(); pp=pads(p,n)
        if md=='constant': return F.pad(d,pp,value=float(x[2]) if len(x)>2 and x[2] is not None else 0.)
        while len(pp)>2 and pp[-1]==0 and pp[-2]==0: pp=pp[:-2]
        q=d if d.dim()>len(pp)//2 else d[None]
        return F.pad(q,pp,mode={'edge':'replicate','reflect':'reflect'}[md]).reshape(d.shape[:-1]+(-1,)) if len(pp)==2 else F.pad(d,pp,mode={'edge':'replicate','reflect':'reflect'}[md])
    if op=='Conv':
        k=x[1].dim()-2; p=a.get('pads',[0]*2*k); d=x[0]
        if any(p): d=F.pad(d,pads(p,k))
        return [F.conv1d,F.conv2d][k-1](d,x[1],x[2] if len(x)>2 else None,a.get('strides',[1]*k),0,a.get('dilations',[1]*k),a.get('group',1))
    if op=='LayerNormalization': ax=a.get('axis',-1)%x[0].dim(); return F.layer_norm(x[0],x[0].shape[ax:],x[1],x[2] if len(x)>2 else None,a.get('epsilon',1e-5))
    if op=='BatchNormalization': return F.batch_norm(x[0],x[3],x[4],x[1],x[2],False,0,a.get('epsilon',1e-5))
    if op=='Gemm':
        p=x[0].T if a.get('transA') else x[0]; q=x[1].T if a.get('transB') else x[1]; r=a.get('alpha',1.)*(p@q); return r+a.get('beta',1.)*x[2] if len(x)>2 else r
    if op=='Split':
        ax=a.get('axis',0); return torch.split(x[0],ints(x[1]) if len(x)>1 else x[0].shape[ax]//no,ax)
    if op=='ReduceSum':
        ax=ints(x[1]) if len(x)>1 and x[1] is not None else a.get('axes'); return x[0].sum(ax,keepdim=bool(a.get('keepdims',1))) if ax else x[0].sum()
    if op=='Clip': return torch.clamp(x[0],None if len(x)<2 or x[1] is None else x[1].item(),None if len(x)<3 or x[2] is None else x[2].item())
    if op=='Div': return torch.div(x[0],x[1],rounding_mode='trunc') if not x[0].is_floating_point() else x[0]/x[1]
    if op=='Expand': return x[0]*torch.ones(ints(x[1]),dtype=x[0].dtype) if x[0].dtype!=torch.bool else x[0].expand(torch.broadcast_shapes(x[0].shape,tuple(ints(x[1]))))
    if op=='PRelu': return torch.where(x[0]>=0,x[0],x[0]*x[1])
    if op=='Softmax': return torch.softmax(x[0],a.get('axis',-1))
    if op=='Cast': return x[0].to(DT[a['to']])
    if op=='Tile': return x[0].repeat(ints(x[1]))
    return {'Mul':lambda p,q:p*q,'Add':lambda p,q:p+q,'Sub':lambda p,q:p-q,'MatMul':lambda p,q:p@q,'Pow':lambda p,q:p**q,'Equal':lambda p,q:p==q,'Where':lambda c,p,q:torch.where(c,p,q),'Erf':torch.erf,'Relu':torch.relu,'Exp':torch.exp,'Tanh':torch.tanh,'Sin':torch.sin,'Cos':torch.cos,'Softplus':F.softplus,'Reciprocal':lambda p:1/p}[op](*x)
class Voice:
    def __init__(s): s.d,s.t,s.v,s.o=[Net(n) for n in('duration_predictor','text_encoder','vector_estimator','vocoder')]; s.idx=json.load(open(A+'unicode_indexer.json'))
    def ids(s,text,lang='en'):
        i=torch.tensor([[s.idx[ord(c)] for c in f'<{lang}>'+unicodedata.normalize('NFKD',text)+f'</{lang}>']]); return i,torch.ones(1,1,i.shape[1])
    def secs(s,text,dp):
        i,m=s.ids(text); return float(s.d(text_ids=i,style_dp=dp,text_mask=m).reshape(-1)[0])/1.05
    def latent(s,text,ttl,secs,steps=5,seed=1,ck=False,noise=None):
        from torch.utils.checkpoint import checkpoint
        i,m=s.ids(text); emb=s.t(text_ids=i,style_ttl=ttl,text_mask=m); L=math.ceil(secs*44100/3072); x=torch.from_numpy(np.random.default_rng(seed).standard_normal((1,144,L)).astype(np.float32)); lm=torch.ones(1,1,L)
        f=lambda x,emb,ttl,k:s.v(noisy_latent=x,text_emb=emb,style_ttl=ttl,text_mask=m,latent_mask=lm,current_step=torch.tensor([float(k)]),total_step=torch.tensor([float(steps)]))
        for k in range(steps): x=checkpoint(f,x,emb,ttl,k,use_reentrant=False) if ck else f(x,emb,ttl,k)
        return x
    def audio(s,x,secs): return s.o(latent=x).reshape(-1)[:int(secs*44100)]
def style(n):
    j=json.load(open(A+n+'.json')); return torch.tensor(j['style_ttl']['data']),torch.tensor(j['style_dp']['data'])
