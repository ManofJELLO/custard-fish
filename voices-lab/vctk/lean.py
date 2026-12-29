# the vector estimator without the guidance half, numbers that are single values kept on the CPU, shapes worked out once per length
import torch,gnet; from gnet import *
def up(t): return t.to(C) if torch.is_tensor(t) and t.is_floating_point() and t.device.type=='cpu' and t.dim()>0 else t
gnet.up=up; HEAD='/vector_estimator/vector_field/proj_out/Mul_output_0'
class Lean(GNet):
    def __init__(s,n,cut=True):
        super().__init__(n); s.fold={}
        if cut and n=='vector_estimator':
            s.w['onnx::Tile_1065']=torch.tensor([1,1,1]); new=[]
            for op,i,o,a in s.nodes:
                hit=[q for q in i if q in('style_ttl','text_emb') or q=='/vector_estimator/Tile_output_0'] if op=='Concat' else []
                if hit: s.alias=getattr(s,'alias',{}); s.alias[o[0]]=hit[0]; continue
                new.append((op,[getattr(s,'alias',{}).get(q,q) for q in i],o,a))
                if HEAD in o: break
            need={HEAD}; keep=[]
            for q in reversed(new):
                if any(o in need for o in q[2]): keep.append(q); need|=set(q[1])
            s.nodes=keep[::-1]; s.outs=[HEAD]; s.last={}
            for i,(o,a,b,c) in enumerate(s.nodes):
                for x in a: s.last[x]=i
    def __call__(s,**kw):
        key=tuple((k,tuple(v.shape)) for k,v in kw.items()); f=s.fold.get(key)
        if f is None: # the first time at a size: remember everything that is a whole number on the CPU (shapes), and which nodes made it
            e=dict(kw); f={}; g=lambda k:None if k=='' else (e[k] if k in e else s.w[k]); dyn=set(kw)
            with torch.no_grad():
                for i_,(op,ins,outs,a) in enumerate(s.nodes):
                    r=gnet.net.run(op,[g(k) for k in ins],a,len(outs)); r=r if isinstance(r,(list,tuple)) else [r]
                    for k in set(ins): # held all of them until the end: 5 GB for eight long sentences
                        if s.last.get(k)==i_ and k in e and k not in kw: del e[k]
                    for k,v in zip(outs,r): e[k]=v
                    if op=='Shape' or not any(k in dyn for k in ins):
                        for k,v in zip(outs,r): f[k]=v
                    else: dyn|=set(outs)
            nodes=[n for n in s.nodes if n[2][0] not in f]; last={}
            for i,n in enumerate(nodes):
                for x in n[1]: last[x]=i
            used={x for n in nodes for x in n[1]}; f=({k:v for k,v in f.items() if k in used},nodes,last); s.fold[key]=f
        c,nodes,last=f; e=dict(kw)
        for i,(op,ins,outs,a) in enumerate(nodes):
            x=[None if k=='' else e[k] if k in e else c[k] if k in c else s.w[k] for k in ins]; r=gnet.net.run(op,x,a,len(outs)); r=r if isinstance(r,(list,tuple)) else [r]
            for k,v in zip(outs,r): e[k]=v
            for k in ins:
                if last[k]==i and k in e and k not in s.outs: del e[k]
        return e[s.outs[0]]
class LVoice(GVoice):
    def __init__(s): super().__init__(); s.f=Lean('vector_estimator'); s.t=Lean('text_encoder'); s.d=Lean('duration_predictor'); s.v=Lean('vector_estimator',cut=False); s.o=Lean('vocoder')
    def flow(s,x,t,emb,ttl,m,lm): return s.f(noisy_latent=x,text_emb=emb,style_ttl=ttl,text_mask=m,latent_mask=lm,current_step=t,total_step=torch.ones_like(t))
