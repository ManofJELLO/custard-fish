# the group's voice moved away from every person in it (and from the ready voices), staying clean, steady and near its own pitch
from wmake import *
import re
SH_=["Sorry.","May I search your files?","Okay.","May I run a command?","Done, it's saved."]
def shorts_(s,d): return [read(logp(np.pad(a,4000))).split() for sd in(21,22) for a in talk_(s,d,SH_,seed=sd)]
if __name__=='__main__':
    FT=torch.load(HOME+'fits10.pt'); FC_=faces(); tx=native(); f=HOME+'made.pt'; OUT=torch.load(f); T1=time.time(); rng=np.random.default_rng(5); names_=list(FC_); FM=np.array([FC_[n] for n in names_]); probe_=[tx[0],tx[3],EN[1],EN[2]]; ONLY=os.environ.get('ONLY','FM'); SD=float(os.environ.get('SD','.16')); GOAL=float(os.environ.get('GOAL','.48'))
    for g in ONLY:
        ns=[n for n in FT if n[0]==g]; b,bd=OUT[g+'+0.6']; mean=[sum(FT[n][j] for n in ns)/len(ns) for j in(0,1)]; dv=torch.cat([torch.stack([FT[n][0]-mean[0] for n in ns]).reshape(len(ns),50,256)]); M_=len(dv)
        def mk(c): return unit(b+torch.tensordot(torch.tensor(c,dtype=torch.float32),dv,1)[None])
        def ev(c):
            s=mk(c); A=talk_(s,bd,probe_[:2],LANG_)+talk_(s,bd,probe_[2:]); a=np.concatenate(A); w=who(a); st=streak(A); m=mos(A); p=pitch(a); return dict(c=c,s=s,near=float((FM@w).max()),ready=float((preset@w).max()),w=w,st=st[1],m=m,p=p[0],own=float(w@w0) if w0 is not None else 1.)
        w0=None; z=ev(np.zeros(M_)); w0=z['w']; ref=shorts_(b,bd); print(C_NAME,g,'average: nearest %.2f ready %.2f pitch %.0f'%(z['near'],z['ready'],z['p']),flush=True)
        cost=lambda r:1.2*max(r['near'],GOAL)+.6*max(0,r['ready']-.5)+.12*np.linalg.norm(r['c'])+.004*max(0,r['st']-4)+.4*max(0,z['m'][1]-r['m'][1])+.3*max(0,z['m'][0]-r['m'][0])+.01*max(0,abs(r['p']-z['p'])-12)+.4*max(0,.7-r['own'])
        m_=np.zeros(M_); sd=np.full(M_,SD); best=z
        for gen in range(8):
            R=sorted([ev(m_+sd*rng.standard_normal(M_)) for _ in range(18)],key=cost); best=min([best,R[0]],key=cost); e=np.array([r['c'] for r in R[:5]]); m_=.75*e.mean(0)+.25*m_; sd=np.maximum(.82*sd,.04); print('   ',gen,'nearest %.2f own %.2f cost %.3f'%(best['near'],best['own'],cost(best)),round(time.time()-T1),'s',flush=True)
        x=ed_=[max(0,abs(len(q)-len(r))) for q,r in zip(shorts_(best['s'],bd),ref)]; print('    short phrases: sounds more or less than the average says',x,flush=True)
        s=best['s']; d=paced(s,bd); OUT[g+' away']=(s,d); score(f'{C_NAME} {g} away',s,d,FC_,tx); torch.save(OUT,f)
