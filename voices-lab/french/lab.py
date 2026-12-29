# shared by the experiments: say, noise score, accent score
import sys,os,json,time; sys.path[:0]=[os.path.expanduser('~/.cache/fsc-vctk'),os.path.expanduser('~/.cache/fsc-vctk/crisp'),os.path.expanduser('~/.cache/fsc-aaf')]
import torch; torch.cuda.set_per_process_memory_fraction(5.5*2**30/torch.cuda.get_device_properties(0).total_memory)
from lean import *; import numpy as np,soundfile as sf,onnxruntime as ort; from scipy.signal import resample_poly
from phones import logp,I; from hear import who,pitch; from meas import ltas,sharp,contrast; from enc8 import nice,A_,low; from spk import TX,R as REC
unit=lambda s:s/s.norm(dim=-1,keepdim=True); v=LVoice(); ids=v.ids; LANG=['fr']; v.ids=lambda t,lang=None:ids(t,lang or LANG[0]); T0=time.time()
W=json.load(open(A_+'who.json')); C_=sorted(json.load(open(A_+'clean.json'))); P=['F1','F2','F3','F4','F5','M1','M2','M3','M4','M5']
same=[nice(TX[k]) for s in (W['F'][0],W['M'][0]) for k in C_ if k.startswith(s)][:40:2][:16]
def say(s,d,t,seed=1,lang='fr',sp=1.):
    LANG[0]=lang
    with torch.no_grad(): q=v.secs([t],d)*sp; return v.audio(v.latent([t],s,q,seed=seed)[0])[0].cpu().numpy()[:int(float(q)*44100)]
_m=ort.InferenceSession(A_+'mos/sig_bak_ovr.onnx',providers=['CPUExecutionProvider'])
def mos(A): # speech, background, all of it: 1 bad to 5 good
    x=np.concatenate([resample_poly(a/np.sqrt((a**2).mean()+1e-12)*.06,160,441) for a in A]).astype('f'); N=int(9.01*16000); x=np.tile(x,int(np.ceil(N/len(x))) if len(x)<N else 1); r=np.array([_m.run(None,{'input_1':x[i:i+N][None]})[0][0] for i in range(0,len(x)-N+1,48000)])
    p=[np.poly1d(q) for q in([-.08397278,1.22083953,.0052439],[-.13166888,1.60915514,-.39604546],[-.06766283,1.11546468,.04602535])]; return [float(f(r[:,i]).mean()) for i,f in enumerate(p)]
roll=[i for i,p in I.items() if p in('r','ɾ')]; thr=[i for i,p in I.items() if p in('ʁ','ʀ','x','χ','ɣ')]; keep=[i for i,q in I.items() if q not in('<pad>','<s>','</s>','<unk>','|') and i not in roll+thr]
def heard(A): p=sum(np.exp(logp(x)).sum(0) for x in A); q=np.zeros(len(p)); q[keep]=p[keep]; return np.sqrt(q/q.sum()),p[roll].sum()/(p[roll].sum()+p[thr].sum())
def raw_(k): return resample_poly(sf.read(REC+f'speech/train/yaounde/read/{k[:-5]}/{k}.wav')[0],441,160)
def ruler():
    f=A_+'ruler.npz'
    if not os.path.exists(f): X=[heard([raw_(k) for k in C_ if k.startswith(s)][:20])[0] for g in 'FM' for s in W[g]]; Y=[heard([say(*style(p),t) for t in same])[0] for p in P]; np.savez(f,X=X,Y=Y)
    z=np.load(f); return z['X'].mean(0),z['Y'].mean(0)
RX,RY=ruler(); dd=RX-RY; FACE={}
def face(s):
    if s not in FACE: FACE[s]=who(np.concatenate([raw_(k) for k in C_ if k.startswith(s)][:10]))
    return FACE[s]
def score(n,A,near=None):
    h,r=heard(A); a=np.concatenate([x/np.sqrt((x**2).mean()+1e-12)*.06 for x in A]); m=mos(A); l=ltas(a); out=dict(mos=m,accent=float((h-RY)@dd/(dd@dd)),r=float(r),high=l[4],sharp=float(np.mean(sharp(a))),form=float(contrast(a)),like=float(who(a)@face(near)) if near else None)
    print('%-26s speech %.2f background %.2f all %.2f | accent %.2f rolled %.0f%% | 4-8k %.0f sharp %.1f formants %.2f'%(n,*m,out['accent'],100*r,l[4],out['sharp'],out['form']),'| like them %.2f'%out['like'] if near else '',round(time.time()-T0),'s',flush=True); return out
