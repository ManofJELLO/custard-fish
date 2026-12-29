src=open(__import__('os').path.expanduser('~/.cache/fsc-aaf/final.py')).read()
exec(src[:src.index("V={}\nfor g in 'FM'")])
import re; exec(src[src.index("def say("):src.index("for g in 'FM':\n    rec=")])
from mix import raw,F,M
QUS=(sum(style(p)[0] for p in('F1','F2','F3','F4'))/4-raw(F('us')))/2+(sum(style(p)[0] for p in('M1','M2','M3','M4'))/4-raw(M('us')))/2
P=['F1','F2','F3','F4','F5','M1','M2','M3','M4','M5']; V={}; SP=.88
for g in 'FM':
    a=avg(g)
    for k in(.6,1.,1.4): V[f'{g}+{k}']=(unit(a[0]+k*QUS),a[1])
    V[f'{g}+0']=a
torch.save(V,A_+'cameroon2.pt'); say0=say
def say(s,d,t,seed=1,lang='fr',sp=1.):
    LANG[0]=lang
    with torch.no_grad(): q=v.secs([t],d)*sp; return v.audio(v.latent([t],s,q,seed=seed)[0])[0].cpu().numpy()[:int(float(q)*44100)]
TT=TT[:20]; K=K[:20]
rec=lambda k:resample_poly(sf.read(A_+f'x/African_Accented_French/speech/train/yaounde/read/{k[:-5]}/{k}.wav')[0],441,160)
# accent apart from r: which sounds the recogniser hears, real people against ready voices (left one out)
def dist(A): p=sum(np.exp(logp(x)).sum(0) for x in A); keep=[i for i,q in I.items() if q not in('<pad>','<s>','</s>','<unk>','|') and i not in roll+thr]; q=np.zeros(len(p)); q[keep]=p[keep]; return np.sqrt(q/q.sum())
X=[dist([rec(k) for k in sorted(C_) if k.startswith(s)][:20]) for g in 'FM' for s in W[g]]
same=[nice(TX[k]) for s in (W['F'][0],W['M'][0]) for k in sorted(C_) if k.startswith(s)][:40:2]
Y=[dist([say(*style(p),t) for t in same]) for p in P]; X,Y=np.array(X),np.array(Y)
def side(z,X_,Y_): d=X_.mean(0)-Y_.mean(0); return float((z-Y_.mean(0))@d/(d@d))
print('accent without r, 0 = ready voices, 1 = the speakers. people',[round(side(X[i],np.delete(X,i,0),Y),2) for i in range(len(X))],'ready',[round(side(Y[i],X,np.delete(Y,i,0)),2) for i in range(len(Y))],flush=True)
d=(X.mean(0)-Y.mean(0)); o=np.argsort(-abs(d)); print('sounds heard more (+) or less (-) from people:',[(I[i],round(float(d[i]),3)) for i in o[:12]])
for n in V: A=[say(*V[n],t,sp=SP) for t in TT]; line(n,A); print('     accent without r %.2f'%side(dist([say(*V[n],t,sp=SP) for t in same]),X,Y),flush=True)
for s in W['F'][:2]+W['M'][:2]: print(s,'own voice file, accent without r %.2f'%side(dist([say(*R[s],t) for t in same]),X,Y),flush=True)
exec(src[src.index("Fr=["):].replace("*V[f'fixed-{g}'],t.replace('ravi','ravie') if g=='F' else t","*V[f'{g}+1.0'],t.replace('ravi','ravie') if g=='F' else t,sp=SP").replace("*V[f'fixed-{g}'],t,lang='en'","*V[f'{g}+1.0'],t,lang='en',sp=SP"))
