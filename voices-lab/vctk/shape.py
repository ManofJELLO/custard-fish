from ours import *; from phones import logp,read; import re; from ruler import feat; import ruler
from contour import T
KS=['011','018']; PX,SEQ=pickle.load(open('phon.pkl','rb')); nf=next(iter(PX.values())).shape[1]
def row(s): return np.concatenate([PX[(s,t)] if (s,t) in PX else np.full((len(SEQ[t]),nf),np.nan) for t in KS]).reshape(-1)
A=np.array([row(s) for s in G['north']+G['south']]); B=np.array([row(s) for s in G['us']]); mu=np.nanmean(np.vstack([A,B]),0); A=np.where(np.isnan(A),mu,A); B=np.where(np.isnan(B),mu,B); dd=A.mean(0)-B.mean(0); sd_=np.sqrt((A.var(0)+B.var(0))/2)+.3; W=dd/sd_**2; W[np.abs(dd/sd_)<.6]=0; cen=(A.mean(0)+B.mean(0))/2; KW=dd@W
brit=lambda aa:float((np.where(np.isnan(x:=np.concatenate([feat(a,t) for a,t in zip(aa,KS)]).reshape(-1)),mu,x)-cen)@W/KW)
v=LVoice(); rng=np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 else 11); T0=time.time(); OUT=torch.load('ours2.pt') if os.path.exists('ours2.pt') else {}; FW=pickle.load(open('ours2.w','rb')) if os.path.exists('ours2.w') else {}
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
def judge(b,c,k,ax):
    ct=torch.tensor(c,dtype=torch.float32); s=unit(b[0]+k*ax[0]+torch.tensordot(ct,dev[0],1)); d=unit(b[1]+k*ax[1]+.5*torch.tensordot(ct,dev[1],1)); aa=say(s,d); a=np.concatenate(aa); w=who(a); return dict(real=float((FA@w).max()),like=names[int((FA@w).argmax())],preset=float((preset@w).max()),pitch=pitch(a),c=c,k=k,s=s,d=d,w=w,uk=brit(aa),secs=len(a)/44100)
SP={'gb-f':(170,205,14.5,'uk',.45,.05),'gb-m':(95,118,11.8,'uk',.45,.05),'gb-m2':(95,118,11.8,'uk',.50,.15),'ny-f-near':(165,200,14.5,'ny',.55,.35),'ny-m-near':(92,115,11.2,'ny',.55,.35),'ny-f-more':(165,200,14.5,'ny',.50,.12),'ny-m-more':(92,115,11.2,'ny',.50,.12)}
show=lambda r:'nearest real %.2f (%s), ready voice %.2f, pitch %.0f range %.1f clear %.1f, british %.2f, %.1f s'%(r['real'],r['like'],r['preset'],*r['pitch'],r['uk'],r['secs'])
for n in sys.argv[1].split(','):
    lo,hi,cl,ax,cap,stay=SP[n]; b=base(n[:4]); axis=uk if ax=='uk' else yu; k0,ks=(.3,.2) if n=='gb-m2' else (.6,.4) if ax=='uk' else (0,0) if 'near' in n else (.75,.2); z=judge(b,np.zeros(N),0,axis); print(n,'average:',show(z),flush=True)
    ref=shorts(*b) if n=='gb-m2' else None
    def cost(r):
        if ref and 'st' not in r: r['st']=unsteady(r['s'],r['d'],ref)
        p,rg,h=r['pitch']; o=max([float(r['w']@w) for m,w in FW.items() if m[:4]!=n[:4]],default=0)
        return .03*r.get('st',0)+1.2*max(r['real'],cap)+.5*max(0,r['preset']-.5)+.01*max(0,lo-p,p-hi)+.04*max(0,cl-h)+.04*max(0,rg-9,5.5-rg)+stay*np.linalg.norm(r['c'])+.3*max(0,o-.5)+(1.2*max(0,.25-r['uk']) if ax=='uk' else 1.*max(0,r['uk']-z['uk']))
    m_=np.zeros(N); sd=np.full(N,.13); km=k0; best=z
    for gen in range(4):
        R=[judge(b,m_+sd*rng.standard_normal(N),max(0,km+ks*rng.standard_normal()),axis) for _ in range(22)]; R.sort(key=cost); best=min([best,R[0]],key=cost); el=R[:6]; e=np.array([r['c'] for r in el]); m_=.7*e.mean(0)+.3*m_; sd=np.maximum(.8*sd,.04); km=np.mean([r['k'] for r in el]); ks*=.8
    r=min([best,judge(b,m_,km,axis)],key=cost); OUT[n]=(r['s'],r['d']); FW[n]=r['w']; print('   shaped: unsteady',r.get('st'),show(r),'| moved %.2f, accent push %.2f'%(float((r['s']-b[0]).norm(dim=-1).mean()),r['k']),round(time.time()-T0),'s',flush=True); torch.save(OUT,'ours2.pt'); pickle.dump(FW,open('ours2.w','wb'))
