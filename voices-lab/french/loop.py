# which way takes the noise out: the voice made anew from (a) its own speech, cleaned; (b) the recordings, through a step that hears past noise; (c) both
import sys; from lab import *; import person,pickle; from person import Fit,START; from enc import Enc; from enc8 import cl; import clean as K; from enc9 import cleaned
F_=Fit(); vv=F_.v; ids_=vv.ids; vv.ids=lambda t,lang='fr':ids_(t,lang); E={}
for n in('enc8','enc9'): E[n]=Enc().to(C); E[n].load_state_dict(torch.load(A_+n+'.pt')); E[n].eval()
T8={k:nice(TX[k]) for k in C_}; ID={k:str(i+1) for i,k in enumerate(C_)}; person.T.update({ID[k]:t for k,t in T8.items()}); f=A_+'loop.pt'; OUT=torch.load(f) if os.path.exists(f) else {}; S={}
def lat(e,y):
    with torch.no_grad(): return E[e](torch.tensor(np.asarray(y),dtype=torch.float32)[None].to(C))
def fit(name,dat,dur=None,start=START,d=None,steps=300):
    if name in OUT: return OUT[name]
    dat={ID[k]:x for k,x in dat.items()}; ks=sorted(dat,key=int); person.TEST=ks[::6]; person.TR=[k for k in ks if k not in person.TEST]
    p=F_.fit(dat,steps=steps,lr=.01,pull=.03,say=name[-8:],start=start); d=d if d is not None else F_.fit_d({ID[k]:x for k,x in dur.items()},steps=120); OUT[name]=(p,d); torch.save(OUT,f); return p,d
def recs(s,e): ks=[k for k in C_ if k.startswith(s)]; y={k:cl(k) for k in ks}; return {k:lat(e,a) for k,a in y.items()},{k:len(a)/44100 for k,a in y.items()}
def own_speech(V,ks,how): # the voice's own speech, put through the cleaning and the step
    dat={}
    for i,k in enumerate(ks):
        with torch.no_grad(): q=vv.secs([T8[k]],V[1]); l,_=vv.latent([T8[k]],V[0],q,seed=100+i); y=vv.audio(l)[0,:l.shape[2]*3072].cpu().numpy()
        if how=='8': y=cleaned(y)
        dat[k]=lat('enc'+how,low(y).copy())
    return dat
def sc(n,near=None): S[n]=score(n,[say(*OUT[n],t) for t in same],near); pickle.dump(S,open(A_+'loop.pkl','wb'))
