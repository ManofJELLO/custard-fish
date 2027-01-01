# a group's voice: average, crispness, pace; scored for scratches in the pauses, hiss, nearest real person
import sys; from corpus import *; os.chdir(V); os.environ.setdefault('PEOPLE','people2'); sys.argv=['x']
from whead import *; import soundfile as sf; from meas import ltas,sharp,contrast; from wbits import nice,A_
sys.path.insert(0,V+'/crisp')
import onnxruntime as ort; from scipy.signal import stft,resample_poly
_m=ort.InferenceSession(A_+'mos/sig_bak_ovr.onnx',providers=['CPUExecutionProvider'])
def mos(A):
    x=np.concatenate([resample_poly(a/np.sqrt((a**2).mean()+1e-12)*.06,160,441) for a in A]).astype('f'); N_=int(9.01*16000); x=np.tile(x,int(np.ceil(N_/len(x))) if len(x)<N_ else 1); r=np.array([_m.run(None,{'input_1':x[i:i+N_][None]})[0][0] for i in range(0,len(x)-N_+1,48000)])
    p=[np.poly1d(q) for q in([-.08397278,1.22083953,.0052439],[-.13166888,1.60915514,-.39604546])]; return [float(f(r[:,i]).mean()) for i,f in enumerate(p)]
def streak(A):
    r=[]
    for a in A:
        a=np.asarray(a,dtype=np.float64); a=a/np.sqrt((a**2).mean()+1e-12); f,_,X=stft(a,44100,nperseg=1024,noverlap=768); P=np.abs(X)**2; lo=10*np.log10(P[(f>80)&(f<6000)].sum(0)+1e-12); hi=10*np.log10(P[(f>8000)&(f<12000)].sum(0)+1e-12); r.append(hi[lo<np.percentile(lo,95)-38]-np.percentile(lo,95))
    r=np.concatenate(r); return float(np.percentile(r,90)),100*float((r>-60).mean())
EN=["Hello! Thank you for your visit.","The weather tomorrow looks mostly sunny, with some wind in the afternoon.","Your meeting with the doctor is on Wednesday morning, at half past nine.","I couldn't find anything about that. Should I search the web instead?"]
_ids=v.ids; LNG=['en']; v.ids=lambda t,lang=None:_ids(t,lang or LNG[0])
def talk_(s,d,texts,lang='en',seed=1):
    LNG[0]=lang; o=[]
    with torch.no_grad():
        for t in texts: q=v.secs([t],d); o.append(v.audio(v.latent([t],s,q,seed=seed)[0])[0].cpu().numpy()[:int(float(q)*44100)])
    LNG[0]='en'; return o
def faces():
    f=HOME+'faces.pt'
    if os.path.exists(f): return torch.load(f,weights_only=False)
    ck=set(json.load(open(HOME+'clean.json'))); J=json.load(open(HOME+'who.json')); R={s:who(np.concatenate([sf.read(HOME+f'clean/{k}.wav')[0] for k,_ in PEOPLE[s] if k in ck][:10])) for s in PEOPLE if any(k in ck for k,_ in PEOPLE[s])}; torch.save(R,f); return R
def native(n=6): # sentences of the recordings' own language, not too long
    ck=sorted(k for k in json.load(open(HOME+'clean.json')) if k in TEXT and 25<len(TEXT[k])<110); return [nice(TEXT[k]) for k in ck[::max(1,len(ck)//n)][:n]]
def score(name,s,d,FC_,tx):
    A=talk_(s,d,tx,LANG_)+talk_(s,d,EN); st=streak(A); m=mos(A); w=who(np.concatenate(A)); near=max(FC_,key=lambda p:float(FC_[p]@w)); a=np.concatenate([x/np.sqrt((x**2).mean()+1e-12)*.06 for x in A]); l=ltas(a); p=pitch(np.concatenate(A))
    print('%-24s scratch %.0f dB %.0f%% | speech %.2f background %.2f | 2-4k %.0f 4-8k %.0f 8-12k %.0f sharp %.1f vowels %.2f | pitch %.0f | nearest person %.2f (%s), ready voice %.2f'%(name,*st,*m,l[3],l[4],l[5],float(np.mean(sharp(a))),float(contrast(a)),p[0],float(FC_[near]@w),near,float((preset@w).max())),flush=True); return dict(streak=st,mos=m,near=float(FC_[near]@w),w=w)
if __name__=='__main__':
    FT=torch.load(HOME+'fits10.pt'); FC_=faces(); tx=native(); OUT={}; f=HOME+'made.pt'
    for n in('F5','M5'): score(n,*style(n),FC_,tx)
    for g in 'FM':
        ns=[n for n in FT if n[0]==g]
        if not ns: continue # a set may hold only women
        b=[unit(sum(FT[n][j] for n in ns)/len(ns)) for j in(0,1)]
        for k in(0,.6,1.): s=unit(b[0]+k*QUS); score(f'{C_NAME} {g} of {len(ns)} +{k}',s,b[1],FC_,tx); OUT[f'{g}+{k}']=(s,b[1])
        s=OUT[f'{g}+0.6'][0]; OUT[g]=(s,paced(s,b[1])); score(f'{C_NAME} {g} paced',*OUT[g],FC_,tx); torch.save(OUT,f)
