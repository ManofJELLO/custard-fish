# what the world's voices need of shape4_head.py, without any single person's file: those are deleted. qus.pt: the crispness direction (wcrisp.py)
import torch; torch.cuda.set_per_process_memory_fraction(5.5*2**30/torch.cuda.get_device_properties(0).total_memory)
import pickle,time,sys,os,json,re; sys.path.insert(0,'crisp'); import numpy as np; from lean import *; from hear import who,pitch; from net import style; from contour import T; from pace2 import TX,EV,span,spoken; from gaps import gaps; from phones import logp,read
unit=lambda s:s/s.norm(dim=-1,keepdim=True); PR=['F1','F2','F3','F4','F5','M1','M2','M3','M4','M5']; KS=['011','018']; v=LVoice(); QUS=torch.load('qus.pt')
def say(s,d):
    with torch.no_grad():
        r=[]
        for t in KS: q=v.secs([T[t]],d); l,_=v.latent([T[t]],s,q); r.append(v.audio(l)[0].cpu().numpy()[:int(float(q)*44100)])
    return r
preset=np.array([who(np.concatenate(say(*style(p)))) for p in PR])
def paced(s,d,goal=1.0): # the timing file set so the speech itself is as quick as F5's
    f5=spoken(v,*style('F5')); X=[T[t] for t in sorted(T)][::2]+EV; st=d.to(C); p=st.clone()
    with torch.no_grad(): y=torch.cat([v.secs([t],p) for t in X])
    for turn in range(3):
        r=spoken(v,s,p.cpu()); k=float(np.exp(np.log(r[:,1]/f5[:,1]).mean())); print('   speech takes %.2f times F5, lead %.2f tail %.2f'%(k,r[:,0].mean(),r[:,2].mean()),flush=True)
        if abs(k/goal-1)<.02 or turn==2: break
        y=(y-.9).clamp(min=.2)*goal/k+.9; p=p.clone().requires_grad_(); o=torch.optim.Adam([p],.005)
        for it in range(120):
            l=(torch.log(torch.cat([v.secs([t],p) for t in X])/y)**2).mean()*100+.02*((p-st)**2).sum(-1).mean(); o.zero_grad(); l.backward(); o.step()
            with torch.no_grad(): p.copy_(unit(p))
        p=p.detach()
    return p.cpu()

