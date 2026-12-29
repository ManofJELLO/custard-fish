import torch; torch.cuda.set_per_process_memory_fraction(5.5*2**30/torch.cuda.get_device_properties(0).total_memory)
from ours import *; from phones import logp,read; import re; from ruler import feat; import ruler
from contour import T
KS=['011','018']; PX,SEQ=pickle.load(open('phon.pkl','rb')); nf=next(iter(PX.values())).shape[1]
def row(s): return np.concatenate([PX[(s,t)] if (s,t) in PX else np.full((len(SEQ[t]),nf),np.nan) for t in KS]).reshape(-1)
A=np.array([row(s) for s in G['north']+G['south']]); B=np.array([row(s) for s in G['us']]); mu=np.nanmean(np.vstack([A,B]),0); A=np.where(np.isnan(A),mu,A); B=np.where(np.isnan(B),mu,B); dd=A.mean(0)-B.mean(0); sd_=np.sqrt((A.var(0)+B.var(0))/2)+.3; W=dd/sd_**2; W[np.abs(dd/sd_)<.6]=0; cen=(A.mean(0)+B.mean(0))/2; KW=dd@W
brit=lambda aa:float((np.where(np.isnan(x:=np.concatenate([feat(a,t) for a,t in zip(aa,KS)]).reshape(-1)),mu,x)-cen)@W/KW)
v=LVoice(); rng=np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 else 11); T0=time.time(); OUT={}; FW={}
uk=[(way('north','us',j)+way('south','us',j))/2 for j in(0,1)]; yu=[way('ny','us',j) for j in(0,1)]
def say(s,d):
    with torch.no_grad():
        r=[]
        for t in KS: q=v.secs([T[t]],d); l,_=v.latent([T[t]],s,q); r.append(v.audio(l)[0].cpu().numpy()[:int(float(q)*44100)])
    return r
SH=["Sorry.","May I search your files?","May I think it through?","Okay.","May I run a command?","Done, it's saved."]
def ed(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a):
        p,d[0]=d[0],i+1
        for j,y in enumerate(b): p,d[j+1]=d[j+1],min(d[j+1]+1,d[j]+1,p+(x!=y))
    return d[-1]
def shorts(s,d,seeds=(21,22)):
    with torch.no_grad(): return [[read(logp(np.pad(v.audio(v.latent([t],s,q,seed=sd)[0])[0].cpu().numpy()[:int(float(q)*44100)],4000))).split() for sd in seeds] for t in SH for q in [v.secs([t],d)]]
def unsteady(s,d,ref): z=[ed(r[0],x) for r,y in zip(ref,shorts(s,d)) for x in y]; return sum(max(0,q-1) for q in z)
preset=np.array([who(np.concatenate(say(*style(p)))) for p in PR])
print('check: F5 %.2f F1 %.2f M5 %.2f M1 %.2f'%tuple(brit(say(*style(p))) for p in('F5','F1','M5','M1')),flush=True)

from pace2 import TX,EV,span,spoken; from gaps import gaps
OLD,_=pickle.load(open('coef.pkl','rb')); 
def who_moves(folder): # whose directions `dev` holds, in its order (ours.py)
    g={k:[x for x in y.split() if os.path.exists(f'{folder}/{x}.pt')] for k,y in json.load(open('groups.json')).items()}
    return [x for k in g for sx in 'FM' for x in [y for y in g[k] if sex[y]==sx] if sum(sex[y]==sx for y in g[k])>1]+list(PR)
was,now=who_moves('people'),who_moves('people2'); assert len(now)==N and all(len(o[1])==len(was) for o in OLD.values()),(len(now),N,len(was))
OLD={n:(k,np.array([dict(zip(was,c)).get(x,0.) for x in now],np.float32),w) for n,(k,c,w) in OLD.items()}
FC=pickle.load(open('faces2.pkl','rb')); FA=np.array([face[n] for n in names]+[FC[n] for n in FC]); names=names+[n+' cleaned' for n in FC]
def noise_(s,d,tx=(TX[0],TX[3]),seeds=(1,)): # the pauses: usual level and the loudest moment, dB under the speech
    g=[]
    with torch.no_grad():
        for t in tx:
            for sd in seeds: q=v.secs([t],d); g+=gaps(v.audio(v.latent([t],s,q,seed=sd)[0])[0].cpu().numpy()[:int(float(q)*44100)])
    g=np.array(g).reshape(-1,3); return (float(np.median(g[:,1])),float(np.percentile(g[:,2],75))) if len(g) else (-60.,-60.)
def judge(b,c,k,ax,n):
    ct=torch.tensor(c,dtype=torch.float32); s=unit(b[0]+k*ax[0]+torch.tensordot(ct,dev[0],1)); d=unit(b[1]+k*ax[1]+.5*torch.tensordot(ct,dev[1],1)); aa=say(s,d); a=np.concatenate(aa); w=who(a); return dict(real=float((FA@w).max()),like=names[int((FA@w).argmax())],preset=float((preset@w).max()),pitch=pitch(a),c=c,k=k,s=s,d=d,w=w,uk=brit(aa),same=float(w@OLD[n][2]),noise=noise_(s,d))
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

sys.path.insert(0,'crisp'); from meas import hiss,ltas,sharp,contrast
O=torch.load('ours3.pt'); CT=[t for t in sorted(T)][:6]
sx_=lambda f:sum(style(p)[0] for p in f)/len(f)
QUS=(sx_(['F1','F2','F3','F4'])-raw(F('us')))/2+(sx_(['M1','M2','M3','M4'])-raw(M('us')))/2
def crisp(s,d,tx=CT):
    with torch.no_grad(): A=[v.audio(v.latent([T[t]],s,q,seed=int(t))[0])[0].cpu().numpy()[:int(float(q)*44100)] for t in tx for q in[v.secs([T[t]],d)]]
    A=[a/np.sqrt((a**2).mean()+1e-12)*.06 for a in A]; l=np.mean([ltas(a) for a in A],0); h=np.median(np.concatenate([hiss(a) for a in A]),0); q=np.mean([sharp(a) for a in A],0); return dict(h=h,l=l,sh=float(np.mean(q)),fo=float(np.mean([contrast(a) for a in A])))
def judge4(n,s,d,W0):
    aa=say(s,d); a=np.concatenate(aa); w=who(a); return dict(s=s,d=d,w=w,same=float(w@W0),real=float((FA@w).max()),like=names[int((FA@w).argmax())],preset=float((preset@w).max()),plike=PR[int((preset@w).argmax())],pitch=pitch(a),uk=brit(aa),noise=noise_(s,d),**crisp(s,d))
show=lambda r:'formants %.2f sharp %.1f | hiss 1-2k %.0f 2-4k %.0f | 2-4k %.0f 4-8k %.0f 8-12k %.0f 12-16k %.0f | same %.2f real %.2f (%s) ready %.2f (%s) pitch %.0f range %.1f clear %.1f brit %.2f pauses %.0f/%.0f'%(r['fo'],r['sh'],r['h'][1],r['h'][2],*r['l'][3:],r['same'],r['real'],r['like'],r['preset'],r['plike'],*r['pitch'],r['uk'],*r['noise'])
