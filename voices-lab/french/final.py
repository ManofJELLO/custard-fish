import sys,os,json; sys.path[:0]=[os.path.expanduser('~/.cache/fsc-vctk'),os.path.expanduser('~/.cache/fsc-vctk/crisp'),os.path.expanduser('~/.cache/fsc-aaf')]
import torch; torch.cuda.set_per_process_memory_fraction(5.5*2**30/torch.cuda.get_device_properties(0).total_memory)
from lean import *; import numpy as np,soundfile as sf; from scipy.signal import resample_poly
from phones import logp,I; from hear import who,pitch; from meas import hiss,ltas,sharp,contrast; from enc8 import nice,A_,low; from spk import TX
unit=lambda s:s/s.norm(dim=-1,keepdim=True); v=LVoice(); ids=v.ids; LANG=['fr']; v.ids=lambda t,lang=None:ids(t,lang or LANG[0])
R=torch.load(A_+'fits.pt'); W=json.load(open(A_+'who.json')); own=[n for n in R if n.startswith('own-')]
D=[sum(style(n[4:])[j]-R[n][j] for n in own)/len(own) for j in(0,1)]
avg=lambda g:[unit(sum(R[s][j] for s in W[g] if s in R)/sum(s in R for s in W[g])) for j in(0,1)]
V={}
for g in 'FM': a=avg(g); V[f'avg-{g}']=a; V[f'fixed-{g}']=(unit(a[0]+D[0]),unit(a[1]+D[1]))
torch.save(V,A_+'cameroon.pt')
def say(s,d,t,seed=1,lang='fr'):
    LANG[0]=lang
    with torch.no_grad(): q=v.secs([t],d); return v.audio(v.latent([t],s,q,seed=seed)[0])[0].cpu().numpy()[:int(float(q)*44100)]
C_=json.load(open(A_+'clean.json')); K=[k for s in W['F'][:5]+W['M'][:5] for k in sorted(C_) if k.startswith(s)][::11]; TT=[nice(TX[k]) for k in K]
roll=[i for i,p in I.items() if p in('r','ɾ')]; thr=[i for i,p in I.items() if p in('ʁ','ʀ','x','χ','ɣ')]
def rr(A):
    a=b=0
    for x in A: p=np.exp(logp(x)); a+=p[:,roll].sum(); b+=p[:,thr].sum()
    return a/(a+b)
def m(A): A=[a/np.sqrt((a**2).mean()+1e-12)*.06 for a in A]; H=np.concatenate([hiss(a) for a in A]); l=np.mean([ltas(a) for a in A],0); return [*np.median(H,0)[1:3],*l[3:],np.mean([sharp(a) for a in A]),np.mean([contrast(a) for a in A])]
def line(n,A): print('%-22s rolled r %.0f%% of all r | hiss 1-2k %.0f 2-4k %.0f | 2-4k %.0f 4-8k %.0f 8-12k %.0f 12-16k %.0f | sharp %.1f formants %.2f'%(n,100*rr(A),*m(A)),'| pitch %.0f range %.1f clear %.1f | %.1f s'%(*pitch(np.concatenate(A)),sum(map(len,A))/44100),flush=True)
for g in 'FM':
    rec=[resample_poly(sf.read(A_+f'x/African_Accented_French/speech/train/yaounde/read/{k[:-5]}/{k}.wav')[0],441,160) for k in K if k[:-5] in W[g]]; line(f'real people {g}',rec)
for n in('F5','F1','M5','M1'): line(n+' in French',[say(*style(n),t) for t in TT])
for n in V: line(n+' in French',[say(*V[n],t) for t in TT])
for s in W['F'][:3]+W['M'][:3]:
    if s in R: line(s+' voice file',[say(*R[s],t) for t in TT])
w={n:who(np.concatenate([say(*V[n],t) for t in TT[:4]])) for n in V}
FA={s:who(np.concatenate([resample_poly(sf.read(A_+f'x/African_Accented_French/speech/train/yaounde/read/{k[:-5]}/{k}.wav')[0],441,160) for k in sorted(C_) if k.startswith(s)][:8])) for g in 'FM' for s in W[g]}
PR={n:who(np.concatenate([say(*style(n),t) for t in TT[:4]])) for n in('F1','F2','F3','F4','F5','M1','M2','M3','M4','M5')}
for n in V: a=max(FA,key=lambda s:FA[s]@w[n]); b=max(PR,key=lambda s:PR[s]@w[n]); print(n,'nearest person %.2f (%s), nearest ready voice %.2f (%s)'%(FA[a]@w[n],a,PR[b]@w[n],b))
for n in own: print(n,'like the original: %.2f'%(PR[n[4:]]@who(np.concatenate([say(*R[n],t) for t in TT[:4]]))) if n[4:] in PR else '')
# samples
Fr=["Bonjour ! Je suis ravi de vous parler aujourd'hui.","Il fera beau demain, avec un peu de vent dans l'après-midi.","Votre rendez-vous avec le docteur est mercredi matin, à neuf heures trente.","Je n'ai rien trouvé à ce sujet. Voulez-vous que je regarde ailleurs ?"]
En=["Hello! I'm glad to talk to you today.","The weather tomorrow looks mostly sunny, with some wind in the afternoon.","Your meeting with the doctor is on Wednesday morning, at half past nine.","I couldn't find anything about that. Should I search the web instead?"]
Z=lambda s:np.zeros(int(44100*s)); B=np.sin(np.arange(4410)*2*np.pi*660/44100)*np.hanning(4410)*.05; lev=lambda a:a*(.1/np.sqrt((a[np.abs(a)>.01]**2).mean())); os.makedirs(A_+'listen',exist_ok=True)
for i,(g,nm,ref) in enumerate((('F','woman','F5'),('M','man','M5')),1):
    real=[lev(np.float64(sf.read(A_+f'clean/{k}.wav')[0])) for s in W[g][:4] for k in sorted(C_) if k.startswith(s)][5::44]
    o=[]
    for k,part in enumerate((real,[lev(say(*V[f'fixed-{g}'],t.replace('ravi','ravie') if g=='F' else t)) for t in Fr],[lev(say(*style(ref),t.replace('ravi','ravie') if g=='F' else t)) for t in Fr],[lev(say(*V[f'fixed-{g}'],t,lang='en')) for t in En],[lev(say(*style(ref),t,lang='en')) for t in En]),1):
        o+=[x for _ in range(k) for x in(B,Z(.12))]+[Z(.3)]; [o.extend([a,Z(.4)]) for a in part]; o.append(Z(.6))
    y=np.concatenate(o); y*=min(1,.97/abs(y).max()); sf.write(A_+f'listen/{i}-Cameroonian-French-{nm}.wav',y,44100,subtype='PCM_16'); print(nm,round(len(y)/44100),'s')
