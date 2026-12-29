# a voice file for each Cameroonian speaker; and for ready voices heard the same way, which shows what the method itself loses
import sys,os,json,time; sys.path[:0]=[os.path.expanduser('~/.cache/fsc-vctk'),os.path.expanduser('~/.cache/fsc-aaf')]
import torch; torch.cuda.set_per_process_memory_fraction(5*2**30/torch.cuda.get_device_properties(0).total_memory)
import person; from person import *; from enc8 import cl,low,nice,A_; from spk import TX
F_=Fit(); F_.e.load_state_dict(torch.load(A_+'enc8.pt')); v=F_.v; ids=v.ids; v.ids=lambda t,lang='fr':ids(t,lang)
W=json.load(open(A_+'who.json')); C_=sorted(json.load(open(A_+'clean.json'))); T8={k:nice(TX[k]) for k in C_}; T0=time.time(); OUT=torch.load(A_+'fits.pt') if os.path.exists(A_+'fits.pt') else {}
ID={k:str(i+1) for i,k in enumerate(C_)}
def fit(name,dat,dur,start=START):
    dat={ID[k]:x for k,x in dat.items()}; dur={ID[k]:x for k,x in dur.items()}
    ks=sorted(dat,key=int); person.T.update({ID[k]:t for k,t in T8.items()}); person.TEST=ks[::6]; person.TR=[k for k in ks if k not in person.TEST]
    p=F_.fit(dat,steps=300,lr=.01,pull=.03,say=name[-8:],start=start); d=F_.fit_d(dur,steps=120); OUT[name]=(p,d); torch.save(OUT,A_+'fits.pt'); print('   ',name,round(time.time()-T0),'s',flush=True); return p,d
ref=[k for k in C_ if k.startswith('ctell1-10')][:15]+[k for k in C_ if k.startswith('ctell2-20')][:15]
for n in('F5','M5','F1','M1','F3','M2','F4','M3'):
    if 'own-'+n in OUT: continue
    s_,d_=style(n); dat={}; dur={}
    with torch.no_grad():
        for i,k in enumerate(ref): q=v.secs([T8[k]],d_); l,_=v.latent([T8[k]],s_,q,seed=i); y=v.audio(l)[0,:l.shape[2]*3072].cpu().numpy(); dat[k]=F_.data(None,torch.tensor(low(y)+np.random.default_rng(i).standard_normal(len(y))*3e-5,dtype=torch.float32)); dur[k]=float(q)
    p,_=fit('own-'+n,dat,dur); c=lambda a,b:float((a*b).sum(-1).mean()); print('    closeness to the true file: start %.2f, fitted %.2f'%(c(START,s_),c(p,s_)),flush=True)
for sx in 'FM':
    for s in W[sx]:
        if s in OUT: continue
        dat={}; dur={}
        for k in [k for k in C_ if k.startswith(s)]: a=cl(k); dat[k]=F_.data(None,a); dur[k]=len(a)/44100
        fit(s,dat,dur)
