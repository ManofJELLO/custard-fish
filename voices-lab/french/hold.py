# the fit makes noise of its own: hold it back. Known answer first (F5, M5 from their own speech), then the two people
from loop import *; import math,random; from mix import raw as mraw,F as mF,M as mM
QUS=(sum(style(p)[0] for p in('F1','F2','F3','F4'))/4-mraw(mF('us')))/2+(sum(style(p)[0] for p in('M1','M2','M3','M4'))/4-mraw(mM('us')))/2
TEN=torch.stack([style(p)[0].reshape(50,256) for p in P])
def fit_r(name,dat,d,rank=0,pull=.03,steps=300,lr=.01,leave=None): # the change from the common voice as a product of two narrow matrices
    if name in OUT: return
    dat={ID[k]:x for k,x in dat.items()}; ks=sorted(dat,key=int); te=ks[::6]; tr=[k for k in ks if k not in te]; st=START.to(C)
    if rank: u=(torch.zeros(50,rank,device=C)).requires_grad_(); w=(torch.randn(rank,256,generator=torch.Generator().manual_seed(0)).to(C)/16).requires_grad_(); ps=[u,w]; now=lambda:unit(st+(u@w)[None])
    else: x=torch.zeros_like(st).requires_grad_(); ps=[x]; now=lambda:unit(st+x)
    o=torch.optim.Adam(ps,lr*(3 if rank else 1),betas=(.9,.99)); g=torch.Generator().manual_seed(0); r=random.Random(0); lr0=o.param_groups[0]['lr']
    for it in range(steps):
        o.param_groups[0]['lr']=lr0*min(1,(it+1)/20)*(.5+.5*math.cos(math.pi*it/steps))
        if it%len(tr)==0: r.shuffle(tr)
        k=tr[it%len(tr)]; p=now(); l=F_.loss(p,dat[k],person.T[k],6,g)+pull*((p-st)**2).sum(-1).mean(); o.zero_grad(); l.backward(); o.step()
    p=now().detach().cpu(); print(name,'unseen %.4f moved %.2f'%(F_.test(p,dat,te).mean(),float((p-START).norm(dim=-1).mean())),flush=True); OUT[name]=(p,d); torch.save(OUT,f)
ref=[k for k in C_ if k.startswith('ctell1-10')][:15]+[k for k in C_ if k.startswith('ctell2-20')][:15]; J={}
for n in('F5','M5'): J[n]=(own_speech(style(n),ref,'9'),style(n)[1],None)
for s in('ctell2-26','ctell2-30'): J[s]=(recs(s,'enc8')[0],OUT[s+' 8'][1],s)
OUT['common']=(START,style('F5')[1]); sc('common')
for n,(dat,d,near) in J.items():
    for tag,kw in(('plain',{}),('pull .3',dict(pull=.3)),('rank 4',dict(rank=4)),('rank 12',dict(rank=12)),('rank 12 long',dict(rank=12,steps=900))): fit_r(f'{n} {tag}',dat,d,**kw); sc(f'{n} {tag}',near)
for s in('ctell2-26','ctell2-30'):
    p,d=OUT[s+' 8']
    for a in(.8,.6): OUT[f'{s} shrunk {a}']=(unit(START+a*(p-START)),d); sc(f'{s} shrunk {a}',s)
    for t in(' 8',' rank 12'): q=OUT[s+t][0]; OUT[s+t+' crisp']=(unit(q+.6*QUS),d); sc(s+t+' crisp',s)
torch.save(OUT,f)
