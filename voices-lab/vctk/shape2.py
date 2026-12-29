from ours import *; from phones import logp,read; import re; from ruler import feat; import ruler
from contour import T
KS=['011','018']; PX,SEQ=pickle.load(open('phon.pkl','rb')); nf=next(iter(PX.values())).shape[1]
def row(s): return np.concatenate([PX[(s,t)] if (s,t) in PX else np.full((len(SEQ[t]),nf),np.nan) for t in KS]).reshape(-1)
A=np.array([row(s) for s in G['north']+G['south']]); B=np.array([row(s) for s in G['us']]); mu=np.nanmean(np.vstack([A,B]),0); A=np.where(np.isnan(A),mu,A); B=np.where(np.isnan(B),mu,B); dd=A.mean(0)-B.mean(0); sd_=np.sqrt((A.var(0)+B.var(0))/2)+.3; W=dd/sd_**2; W[np.abs(dd/sd_)<.6]=0; cen=(A.mean(0)+B.mean(0))/2; KW=dd@W
brit=lambda aa:float((np.where(np.isnan(x:=np.concatenate([feat(a,t) for a,t in zip(aa,KS)]).reshape(-1)),mu,x)-cen)@W/KW)
v=LVoice(); rng=np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 else 11); T0=time.time(); OUT=torch.load('ours3.pt') if os.path.exists('ours3.pt') else {}; FW=pickle.load(open('ours3.w','rb')) if os.path.exists('ours3.w') else {}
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
SP={'gb-f':(170,205,14.5,'uk',.50),'gb-m2':(95,118,11.8,'uk',.50),'ny-f-more':(165,200,14.5,'ny',.53),'ny-m-more':(92,115,11.2,'ny',.53)}
show=lambda r:'nearest real %.2f (%s), ready %.2f, like the first one %.2f, pitch %.0f range %.1f clear %.1f, british %.2f, pauses %.0f loudest %.0f dB'%(r['real'],r['like'],r['preset'],r['same'],*r['pitch'],r['uk'],*r['noise'])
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
for n in sys.argv[1].split(','):
    lo,hi,cl,ax,cap=SP[n]; b=base(n[:4]); axis=uk if ax=='uk' else yu; k0,c0,_=OLD[n]; z=judge(b,np.zeros(N),0,axis,n); print(n,'average:',show(z),flush=True); ref=shorts(*b); same=judge(b,c0,k0,axis,n); print('   same mix:',show(same),flush=True)
    def cost(r):
        if 'st' not in r: r['st']=unsteady(r['s'],r['d'],ref)
        p,rg,h=r['pitch']; o=max([float(r['w']@w) for m,w in FW.items() if m[:4]!=n[:4]],default=0)
        return .03*r['st']+1.2*max(r['real'],cap)+.5*max(0,r['preset']-.5)+.01*max(0,lo-p,p-hi)+.04*max(0,cl-h)+.04*max(0,rg-9,5.5-rg)+.12*np.linalg.norm(r['c'])+.3*max(0,o-.5)+.5*max(0,.8-r['same'])+.012*max(0,r['noise'][0]+54)+.012*max(0,r['noise'][1]+46)+(1.2*max(0,.25-r['uk']) if ax=='uk' else 1.*max(0,r['uk']-z['uk']))
    m_=.7*c0; sd=np.full(N,.08); km=k0; ks=.2; best=same
    for gen in range(5):
        R=[judge(b,m_+sd*rng.standard_normal(N),max(0,km+ks*rng.standard_normal()),axis,n) for _ in range(20)]; R.sort(key=cost); best=min([best,R[0]],key=cost); el=R[:6]; e=np.array([r['c'] for r in el]); m_=.7*e.mean(0)+.3*m_; sd=np.maximum(.8*sd,.03); km=np.mean([r['k'] for r in el]); ks*=.8; print('   ',gen,round(cost(best),3),round(time.time()-T0),'s',flush=True)
    r=min([best,judge(b,m_,km,axis,n)],key=cost); print('   shaped: unsteady',r['st'],show(r),'| accent push %.2f'%r['k'],flush=True); d=paced(r['s'],r['d']); OUT[n]=(r['s'],d); FW[n]=r['w']; OUT['avg-'+n]=(b[0],paced(*b)); print('   more pauses: level %.0f loudest %.0f dB'%noise_(r['s'],d,TX,(1,2,3)),flush=True); torch.save(OUT,'ours3.pt'); pickle.dump(FW,open('ours3.w','wb'))
