# teach a copy of the vector estimator to go in one run, without the guidance half, as far as the unchanged one goes in many
from core import *; import time,random,glob,argparse
P=argparse.ArgumentParser(); P.add_argument('--data',nargs='+'); P.add_argument('--its',type=int,default=300); P.add_argument('--rank',type=int,default=32); P.add_argument('--lr',type=float,default=3e-4); P.add_argument('--k',type=int,default=4); P.add_argument('--out',default='fast/s4.pt'); P.add_argument('--start'); P.add_argument('--unroll',type=float,default=0.); P.add_argument('--bs',type=int,default=8)
def grid(n,s=-.4): u=np.linspace(0,1,n+1); return u+s*(np.cos(np.pi/2*u)-1+u)
G32=grid(32)[::4] # the knots kept
class Student(torch.nn.Module):
    def __init__(s,rank):
        super().__init__(); s.net=Lean('vector_estimator'); s.w0={}; s.A=torch.nn.ParameterDict(); s.B=torch.nn.ParameterDict(); s.D=torch.nn.ParameterDict(); s.names={}
        for op,i,o,a in s.net.nodes:
            for j,k in enumerate(i):
                if k not in s.net.w or k in s.names or not s.net.w[k].is_floating_point() or s.net.w[k].numel()<32: continue
                w=s.net.w[k]; q=f'p{len(s.names)}'
                if (op=='Conv' and j==1 and w.shape[2]==1 and a.get('group',1)==1) or (op=='MatMul' and j==1 and w.dim()==2):
                    r=min(rank,*w.shape[:2]); s.names[k]=q; s.w0[k]=w; s.A[q]=torch.nn.Parameter(torch.randn(w.shape[0],r,device=C)*.02); s.B[q]=torch.nn.Parameter(torch.zeros(r,w.shape[1],device=C))
                elif op in('Conv','LayerNormalization','Gemm') or op=='Mul' and w.dim()==3 and w.shape[1]==512 or op=='Add' and w.dim()==1: s.names[k]=q; s.w0[k]=w; s.D[q]=torch.nn.Parameter(torch.zeros_like(w))
    def put(s):
        for k,q in s.names.items():
            w=s.w0[k]
            if q in s.A: d=s.A[q]@s.B[q]*(1/.02/math.sqrt(s.A[q].shape[1])); s.net.w[k]=w+d.reshape(w.shape)
            else: s.net.w[k]=w+s.D[q]
    def v(s,q,x,t):
        B=x.shape[0]; return s.net(noisy_latent=x,text_emb=q['emb'],style_ttl=q['ttl'],text_mask=q['m'],latent_mask=q['lm'],current_step=torch.full((B,),float(t),device=C),total_step=torch.ones(B,device=C))
    def run(s,q,x,ts):
        for i in range(len(ts)-1): x=x+float(ts[i+1]-ts[i])*s.v(q,x,ts[i])
        return x
def main():
    a=P.parse_args(); st=Student(a.rank); print('to learn:',round(sum(p.numel() for p in st.parameters())/1e6,1),'M numbers',flush=True)
    if a.start: st.load_state_dict(torch.load(a.start,weights_only=False)['state'])
    E=torch.load('fast/data.pt',weights_only=False)['te']; S_=GNet('vocoder'); step=8//a.k; ts=G32[::step]
    def snd(x):
        with torch.no_grad(): return S_(latent=x).reshape(-1)
    R=[snd(q['ref']) for q in E]
    def test(tag):
        st.put(); d=[];b=[]
        with torch.no_grad():
            for q,r in zip(E,R): x=st.run(q,q['z'],ts); d.append(float(((x-q['ref'])**2).mean().sqrt()/(q['ref']**2).mean().sqrt())); b.append(far(snd(x),r))
        print(f'{tag}: {a.k} single runs: latent {np.mean(d):.3f} sound {np.mean(b):.2f} dB worst {np.max(b):.2f}',flush=True); return np.mean(b)
    o=torch.optim.AdamW([dict(params=[p for q in(st.A,st.B) for p in q.values()],k=1.),dict(params=list(st.D.values()),k=.3)],a.lr,betas=(.9,.99),weight_decay=0); r=random.Random(1); t0=time.time(); test('before'); files=list(a.data); it=0; run=[]; best=9e9; ema=None
    while it<a.its:
        r.shuffle(files)
        for f in files:
            D=torch.load(f,weights_only=False); r.shuffle(D)
            for g in D:
                if it>=a.its: break
                X=g['X'].float().to(C); q=dict(emb=g['emb'].float().to(C),m=g['m'].float().to(C),ttl=g['ttl'].float().to(C),lm=torch.ones(X.shape[0],1,X.shape[3],device=C))
                if not torch.isfinite(X).all(): print('a bad batch'); continue
                st.put(); tot=0; far_=r.random()<a.unroll; o.zero_grad()
                if far_: # over the whole way, from its own points
                    n=4 if X.shape[3]>110 else 8; q={k:v[:n] for k,v in q.items()}; x=X[:n,0]; l=0
                    if X.shape[3]>170: q={k:v[:2] for k,v in q.items()}; x=x[:2]
                    x=torch.utils.checkpoint.checkpoint(lambda x:st.run(q,x,ts[:a.k//2+1]),x,use_reentrant=False); l=((x-X[:x.shape[0],4])**2).mean(); x=torch.utils.checkpoint.checkpoint(lambda x:st.run(q,x,ts[a.k//2:]),x,use_reentrant=False); l=l+2*((x-X[:x.shape[0],8])**2).mean(); l.backward(); tot=float(l)
                else:
                    ks=r.sample(range(a.k),2)
                    for c,i in enumerate(ks):
                        h=float(ts[i+1]-ts[i]); x,y=X[:,i*step],X[:,(i+1)*step]; l=((st.v(q,x,ts[i])-(y-x)/h)**2).mean()/2; 
                        if c==0 and len(ks)>1: l.backward(); st.put()
                        else: l.backward()
                        tot+=float(l)
                for z in o.param_groups: z['lr']=a.lr*z['k']*min(1,(it+1)/50)*(.05+.95*(.5+.5*math.cos(math.pi*it/a.its)))
                torch.nn.utils.clip_grad_norm_(st.parameters(),1.); o.step(); tidy(); run.append((far_,tot)); it+=1
                with torch.no_grad():
                    if ema is None: ema={k:v.detach().clone() for k,v in st.state_dict().items()}
                    else:
                        d=min(.995,it/(it+20)); [ema[k].mul_(d).add_(v,alpha=1-d) for k,v in st.state_dict().items()]
                if it%100==0: z=run[-100:]; print(f'  {it}: a step {np.mean([v for f,v in z if not f] or [0]):.3f} the whole way {np.mean([v for f,v in z if f] or [0]):.3f}  {time.time()-t0:.0f} s, {torch.cuda.max_memory_allocated()/2**30:.1f} GB',flush=True)
                if it%500==0 or it==a.its:
                    now={k:v.detach().clone() for k,v in st.state_dict().items()}; st.load_state_dict(ema); z=test(f'after {it}'); torch.save(dict(state=ema,names=st.names,k=a.k,rank=a.rank),a.out); st.load_state_dict(now)
if __name__=='__main__': import torch.utils.checkpoint; main()
