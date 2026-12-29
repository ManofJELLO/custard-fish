# one voice file per person: the file that best explains their recordings to the frozen model
import sys,time,pickle,json,os
from enc import *; from lean import LVoice; from contour import T,G,m as META
TEST=['002','006','010','013','015','017','020']; ts=sorted(T); TR=[t for t in ts if t not in TEST]
P=['F1','F2','F3','F4','F5','M1','M2','M3','M4','M5']; unit=lambda s:s/s.norm(dim=-1,keepdim=True)
START=unit(sum(style(n)[0] for n in P)); START_D=unit(sum(style(n)[1] for n in P))
class Fit:
    def __init__(s): s.v=LVoice(); s.e=Enc().to(C); s.e.load_state_dict(torch.load('enc.pt')); s.e.eval()
    def data(s,k,wave=None): # -> latent, text ids
        with torch.no_grad(): y=(clip(k) if wave is None else wave)[None].to(C); return s.e(y)
    def loss(s,ttl,l,text,n,gen,ts_=None):
        i,mk=s.v.ids([text]); st=ttl.to(C); emb=s.v.t(text_ids=i,style_ttl=st,text_mask=mk).expand(n,-1,-1); lm=torch.ones(n,1,l.shape[2],device=C)
        t=((torch.arange(n)+torch.rand(1,generator=gen))/n).to(C) if ts_ is None else ts_; z=torch.randn(n,144,l.shape[2],generator=gen).to(C); x=(1-t)[:,None,None]*z+t[:,None,None]*l
        f=s.v.flow(x,t,emb,st.expand(n,-1,-1),mk.expand(n,-1,-1),lm); return ((f-(l-z))**2).mean()
    def test(s,ttl,dat,ks,n=8): # same noise every time, so two files can be compared
        with torch.no_grad(): return np.array([float(s.loss(ttl,dat[t],T[t],n,torch.Generator().manual_seed(int(t)))) for t in ks if t in dat])
    def fit(s,dat,steps=500,lr=.01,n=6,pull=.02,start=START,say=''):
        ks=[t for t in TR if t in dat]; ks_=[t for t in TEST if t in dat]; p=start.to(C).clone().requires_grad_(); st=start.to(C); o=torch.optim.Adam([p],lr,betas=(.9,.99)); g=torch.Generator().manual_seed(0); r=random.Random(0); L0=s.test(st,dat,ks_).mean(),s.test(st,dat,ks).mean(); h=[]
        for it in range(steps):
            for q in o.param_groups: q['lr']=lr*min(1,(it+1)/20)*(.5+.5*math.cos(math.pi*it/steps))
            if it%len(ks)==0: r.shuffle(ks)
            t=ks[it%len(ks)]; l=s.loss(p,dat[t],T[t],n,g)+pull*((p-st)**2).sum(-1).mean(); o.zero_grad(); l.backward(); o.step()
            with torch.no_grad(): p.copy_(unit(p))
            if (it+1)%100==0: h.append(round(float(s.test(p,dat,ks_).mean()),4))
        L1=s.test(p,dat,ks_).mean(),s.test(p,dat,ks).mean(); print(f'{say:8} unseen {L0[0]:.4f} -> {L1[0]:.4f} | seen {L0[1]:.4f} -> {L1[1]:.4f} | on the way {h} | moved {float((p-st).norm(dim=-1).mean()):.2f}',flush=True); return p.detach().cpu()
    def fit_d(s,dur,steps=300,start=START_D): # timing: seconds for each sentence
        ks=[t for t in TR if t in dur]; p=start.to(C).clone().requires_grad_(); st=start.to(C); o=torch.optim.Adam([p],.01); y=torch.tensor([dur[t] for t in ks],device=C)
        pr=lambda q:torch.cat([s.v.secs([T[t]],q) for t in ks])
        for it in range(steps):
            l=(torch.log(pr(p)/y)**2).mean()*100+.05*((p-st)**2).sum(-1).mean(); o.zero_grad(); l.backward(); o.step()
            with torch.no_grad(): p.copy_(unit(p))
        return p.detach().cpu()
if __name__=='__main__': # known answer: speech of a ready voice, seen only as sound
    F_=Fit()
    for n in('F3','M2'):
        s_,d_=style(n); dat={}
        with torch.no_grad():
            for t in ts: q=F_.v.secs([T[t]],d_); l,_=F_.v.latent([T[t]],s_,q,seed=int(t)); y=F_.v.audio(l); dat[t]=F_.data(None,y[0].cpu())
        t0=time.time()
        for lr,pull in((.01,.02),(.02,.0),(.03,.02)):
            p=F_.fit(dat,lr=lr,pull=pull,say=f'{n} {lr} {pull}'); c=lambda a,b:float((a*b).sum(-1).mean()); print('   true file scores %.4f, F1 %.4f | closeness to the true file: start %.2f, fitted %.2f'%(F_.test(s_,dat,TEST).mean(),F_.test(style("F1")[0],dat,TEST).mean(),c(START,s_),c(p,s_)),round(time.time()-t0),'s',flush=True); torch.save(p,f'known-{n}-{lr}-{pull}.pt')
