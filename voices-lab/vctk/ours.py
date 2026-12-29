# our own four voices: averages of a group, then moved away from every real speaker, along directions that leave the accents alone
import pickle,time,sys; from lean import *; from mix import *; from hear import who,pitch
import numpy as np
X=[]
face=pickle.load(open('faces.pkl','rb')); names=list(face); FA=np.array([face[n] for n in names]); PR=['F1','F2','F3','F4','F5','M1','M2','M3','M4','M5']
both=lambda j:(lambda f:f)(j)
mf=[sum(raw(M(g),j)-raw(F(g),j) for g in('north','south','us'))/3 for j in(0,1)]
def base(k):
    r=[]
    for j in(0,1):
        if k=='gb-f': x=raw(F('north')+F('south'),j)
        if k=='gb-m': x=raw(M('north')+M('south'),j)
        if k in('ny-f','ny-m'): w=[L[s][j]+(mf[j] if sex[s]=='F' and k=='ny-m' else -mf[j] if sex[s]=='M' and k=='ny-f' else 0) for s in G['ny']]; x=sum(w)/4
        r.append(unit(x))
    return r
AC=[[way(a,b,j).reshape(-1) for a,b in(('north','us'),('south','us'),('ny','us'))] for j in(0,1)]
def clean(d,j): # nothing of the accents left in it
    q=torch.linalg.qr(torch.stack(AC[j],1))[0]; f=d.reshape(-1); return (f-q@(q.T@f)).reshape(d.shape)
dev=[[],[]]
for g in G:
    for f in(F,M):
        for s in f(g):
            if len(f(g))>1: [dev[j].append(L[s][j]-raw(f(g),j)) for j in(0,1)]
pm=[[sum(style(p)[j] for p in PR if p[0]==q)/5 for q in 'FM'] for j in(0,1)]
for p in PR: [dev[j].append((style(p)[j]-pm[j][p[0]=='M'])) for j in(0,1)]
dev=[torch.stack([clean(d,j) for d in dev[j]]) for j in(0,1)]; N=len(dev[0])
