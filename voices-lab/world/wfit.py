# a voice file for each chosen person, through the step that leaves pauses alone (enc10)
from corpus import *; os.chdir(V); import torch,time; torch.cuda.set_per_process_memory_fraction(5.5*2**30/torch.cuda.get_device_properties(0).total_memory)
import person; from person import *; from enc8 import low,nice,A_; import soundfile as sf
FULL=C_NAME in('nigeria',) # whole recordings: the step as it was for the app's voices, nothing cut, no treble made up
def cl(k): # as enc8.cl, for any corpus
    a,_=sf.read(HOME+f'clean/{k}.wav'); e=np.sqrt(np.convolve(a*a,np.ones(882)/882,'same')); on=np.flatnonzero(e>e.max()*.03); lo,hi=on[0],on[-1]; fade=np.minimum(1,np.minimum((np.arange(len(a))-lo+2646)/1764,(hi+4410-np.arange(len(a)))/1764)).clip(0,1)
    a=(a*fade)[max(0,lo-2646):hi+4410]; y=np.zeros(math.ceil((hi-lo+int(.96*44100))/3072)*3072); p=int(.43*44100)-min(lo,2646); y[p:p+len(a)]=a; return torch.tensor((y if FULL else low(y))+np.random.default_rng(0).standard_normal(len(y))*3e-5,dtype=torch.float32)
if __name__=='__main__':
    F_=Fit(); FULL or F_.e.load_state_dict(torch.load(A_+'enc10.pt')); v=F_.v; ids=v.ids; v.ids=lambda t,lang=LANG_:ids(t,lang); w=json.load(open(HOME+'who.json')); w={g:[s if C_NAME!='yaounde' else f'{g}_{s}' for s in w[g]] for g in 'FM'}
    ck=set(json.load(open(HOME+'clean.json'))); T0=time.time(); f=HOME+'fits10.pt'; OUT=torch.load(f) if os.path.exists(f) else {}; ID={k:str(i+1) for i,k in enumerate(sorted(ck))}
    ok=lambda t:all(ord(c) in v.idx or True for c in t)
    for s in w['F']+w['M']:
        if s in OUT: continue
        dat={}; dur={}
        for k,t in PEOPLE[s]:
            if k not in ck: continue
            t=nice(t)
            try: ids([t],LANG_)
            except Exception: continue
            a=cl(k)
            if len(a)>11.5*44100: continue
            person.T[ID[k]]=t; dat[ID[k]]=F_.data(None,a); dur[ID[k]]=len(a)/44100
        ks=sorted(dat,key=int); person.TEST=ks[::6]; person.TR=[k for k in ks if k not in person.TEST]; print(s,len(ks),'clips',flush=True); p=F_.fit(dat,steps=300,lr=.01,pull=.03,say=s[-8:]); d=F_.fit_d(dur,steps=120); OUT[s]=(p,d); torch.save(OUT,f); print('   ',round(time.time()-T0),'s',flush=True)
