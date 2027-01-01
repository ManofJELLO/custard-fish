# the blend of a group's people that is steady in volume, unlike anyone of them, crisp, and near the group's own pitch: a search over their shares and the crispness. CORPUS=spanish ONLY=F wsearch.py
from wsteady import *
import time; from firm import firm
def third(A): C=np.array([course(a) for a in A]); return C[:,1:]-C[:,:1],C[:,0]
NEAR=float(os.environ.get('NEAR','.48')); ESS=float(os.environ.get('ESS','-99')); TAG=os.environ.get('TAG',''); W8=float(os.environ.get('W8','1.2')); WAVE=float(os.environ.get('WAVE','.35')); SWELL=float(os.environ.get('SWELL','0')); FIRM=float(os.environ.get('FIRM','0')); SHARP=float(os.environ.get('SHARP','9.1')); LOW=float(os.environ.get('LOW','.2')); # FIRM: what each dB of harmonics under 14 costs (firm.py)
# SWELL: how much a sentence that grows louder towards its end costs, above 0.6 dB
nt=native(20); TR=[(t,LANG_) for t in W_.SAY.get(LANG_,EN)[1:3]+[t for t in nt if t not in T_es][:5]]+[(t,'en') for t in["The train leaves at ten past seven, so we have plenty of time.","I moved your files to the new folder and made a copy of the old one.","It will be cold tonight, please close the windows before you go to bed."]]
def render(s,d,tx,sd): return [a for l in dict.fromkeys((LANG_,'en')) for a in(talk_(s,d,[t for t,m in tx if m==l],l,seed=sd) if any(m==l for _,m in tx) else [])]
if __name__=='__main__':
    T0=time.time(); FT=torch.load(HOME+'fits10.pt'); FC_=faces(); FM=np.array(list(FC_.values())); REFV=[style('F5'),style('M5'),O4['gb-f'],O4['gb-m2']]; ref=np.mean([third(render(*x,TR,sd))[0] for x in REFV for sd in(11,12)],0); f=HOME+f'steady{TAG}.pt'; OUT=torch.load(f,weights_only=False) if os.path.exists(f) else {}
    DIAL=None # a dial for firmness: the firm ones of Poland's women less the breathy ones, freed of the part that is pitch or a person by being a mean
    if os.environ.get('DIAL'):
        DIAL=torch.load(W0+'dial.pt'); print('dial size %.2f'%float(DIAL.norm()),flush=True)
    for g in os.environ.get('ONLY','FM'):
        rng=np.random.default_rng(3); ns=[n for n in FT if n[0]==g]; mean=sum(FT[n][0] for n in ns)/len(ns); dv=torch.stack([FT[n][0]-mean for n in ns]).reshape(len(ns),50,256); d=M[g+' away'][1]; n_=len(ns)
        mk=lambda c:unit(unit(mean+torch.tensordot(torch.tensor(c[:n_],dtype=torch.float32),dv,1)[None])+float(c[-1])*QUS+(float(c[n_])*DIAL.to(QUS) if DIAL is not None else 0)); p0=None
        def ev(c,seeds):
            s=mk(c); A=[a for sd in seeds for a in render(s,d,TR,sd)]; th,L=third(A); e=th-np.concatenate([ref]*len(seeds)); L=L-L.mean(); w=who(np.concatenate(A)); q=np.concatenate([x/np.sqrt((x**2).mean()+1e-12)*.06 for x in A]); m=mos(A); fi=firm(A)
            r=dict(c=c,s=s,firm=fi[0],voiced=fi[1],wav=float(np.sqrt((e**2).mean())),swell=float(np.percentile(th[:,-1],90)),sent=float(L.std()),near=float((FM@w).max()),ready=float((preset@w).max()),sharp=float(np.mean(sharp(q))),ess=float(esses(A)),pitch=float(pitch(q)[0]),m=m)
            r['cost']=WAVE*r['wav']+SWELL*max(0,r['swell']-.6)+FIRM*(max(0,14-r['firm'])+.15*max(0,74-r['voiced']))+.15*r['sent']+W8*max(0,r['near']-NEAR)+.05*max(0,ESS-r['ess'])+.6*max(0,r['ready']-.55)+.25*max(0,SHARP-r['sharp'])+.012*max(0,abs(r['pitch']-p0)-10)+.5*max(0,4.17-m[1])+.4*max(0,3.6-m[0])+.03*float(np.linalg.norm(c[:n_])) if p0 else 0; return r
        def over(c): # three takes, one at a time (all at once ran out of memory), and their mean
            q=[ev(c,(sd,)) for sd in(21,22,23)]; r=dict(q[0]); r.update({k:float(np.mean([x[k] for x in q])) for k in('wav','firm','voiced','swell','sent','near','ready','sharp','ess','pitch','cost')}); show('finalist',r); return r
        k_=n_+1+(DIAL is not None); z=np.zeros(k_); p0=ev(z,(11,))['pitch']; z[-1]=.45; m_=z.copy(); sd=np.r_[np.full(n_,.22),np.full(k_-n_-1,.2),.12]; m_[n_:-1]=.35; show=lambda t,r:print('%s %s waver %.2f swell %.1f firm %.1f voiced %.0f sentences %.2f nearest %.2f sharp %.1f esses %.0f pitch %.0f crisp %.2f cost %.3f | %ds'%(g,t,r['wav'],r['swell'],r['firm'],r['voiced'],r['sent'],r['near'],r['sharp'],r['ess'],r['pitch'],r['c'][-1],r['cost'],time.time()-T0),flush=True); show('start',ev(z,(11,))); top=[]; g0=0; ck=HOME+f'search-{g}{TAG}.pt' # each round is kept, so that a power cut costs one
        if os.path.exists(ck): g0,m_,sd,top,st_=torch.load(ck,weights_only=False); rng.bit_generator.state=st_; print(g,'goes on at round',g0,flush=True)
        for gen in range(g0,9):
            R=sorted([ev(np.r_[(x:=m_+sd*rng.standard_normal(k_))[:n_],np.clip(x[n_:-1],0,1),np.clip(x[-1],LOW,.8)],(11+gen%3,)) for _ in range(20)],key=lambda r:r['cost']); top+=R[:3]; e=np.array([r['c'] for r in R[:6]]); m_=.8*e.mean(0)+.2*m_; sd=np.maximum(.7*sd+.3*e.std(0),.04); show(f'round {gen}',R[0]); torch.save((gen+1,m_,sd,top,rng.bit_generator.state),ck+'.new'); os.replace(ck+'.new',ck)
        top+=[ev(m_,(11,))]; fin=sorted([over(r['c']) for r in sorted(top,key=lambda r:r['cost'])[:8]],key=lambda r:r['cost'])[0]; show('chosen',fin); OUT[g]=(fin['s'],paced(fin['s'],d)); OUT[g+' shares']=torch.tensor(fin['c']); torch.save(OUT,f)
