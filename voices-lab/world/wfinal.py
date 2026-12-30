# the check that failed us: treble in s sounds and haze, beside F5 and the app's own; then samples. CORPUS=nigeria|spanish
from fidelity import esses; from wmake import *; from meas import hiss
O4=torch.load('ours4.pt'); M=torch.load(HOME+'made.pt')
def haze(A): z=np.concatenate([hiss(np.asarray(a,dtype=np.float64)) for a in A]); return np.median(z,0)
def rough(A): # level between 3 and 7.5 kHz while a dark vowel or nasal sounds, dB under it
    r=[]
    for a in A: f,_,X=stft(a,44100,nperseg=1024,noverlap=768); P=np.abs(X)**2; b=lambda lo,hi:P[(f>=lo)&(f<hi)].sum(0); l=b(80,1000); on=l>np.percentile(l,95)*.05; r+=list(10*np.log10(b(3000,7500)[on]/l[on]+1e-9))
    return np.percentile(r,[25,50])
def still(A): # 1-3 kHz in the pauses, dB under the speech: -100 in clean voices, -65 in those of the treble step
    r=[]
    for a in A: a=np.asarray(a,dtype=np.float64); f,_,X=stft(a,44100,nperseg=1024,noverlap=768); P=np.abs(X)**2+1e-14; t=P[(f>80)&(f<16000)].sum(0); pk=np.percentile(t,95); r.append(10*np.log10(P[(f>=1000)&(f<3000)].sum(0)[t<pk*10**-3.8]/pk))
    return float(np.median(np.concatenate(r)))
import wsay_text as W_; NAT=[] if LANG_=='en' else W_.SAY[LANG_]
for n,(s,d) in {'F5':style('F5'),'M5':style('M5'),'app British woman':O4['gb-f'],'app British man':O4['gb-m2'],C_NAME+' F':M['F away'],C_NAME+' M':M['M away']}.items():
    A=talk_(s,d,EN)+talk_(s,d,EN,seed=2)+(talk_(s,d,NAT,LANG_) if NAT else []); print('%-18s esses %.0f dB | pauses scratchy %.0f%%, level %.0f dB | background %.2f | haze quarter %.0f middle %.0f'%(n,esses(A),streak(A)[1],still(A),mos(A)[1],*rough(A)),flush=True)
Z=lambda s:np.zeros(int(44100*s)); B=np.sin(np.arange(4410)*2*np.pi*660/44100)*np.hanning(4410)*.05; lev=lambda a:a*(.1/np.sqrt((a[np.abs(a)>.01]**2).mean())); o=[]
for k,x in enumerate((O4['gb-f'],M['F away'],O4['gb-m2'],M['M away']),1):
    o+=[x_ for _ in range(k) for x_ in(B,Z(.12))]+[Z(.3)]
    for a in (talk_(*x,NAT,LANG_) if NAT and k in(2,4) else [])+talk_(*x,EN): o+=[lev(a),Z(.35)]
    o.append(Z(.5))
y=np.concatenate(o); y*=min(1,.97/abs(y).max()); sf.write(W0+f'listen/{C_NAME}.wav',y,44100,subtype='PCM_16')
L=W0+'listen/check3/'; os.makedirs(L,exist_ok=True); T_={}
for g in 'FM':
    for l,tx in {'en':EN+W_.EX['en'],**({LANG_:NAT+native()} if NAT else {})}.items():
        for i,(t,a) in enumerate(zip(tx,talk_(*M[g+' away'],tx,l))): k=f'{C_NAME}{g}_{l}_{l}_{i}'; sf.write(L+k+'.wav',resample_poly(a,160,441)*3,16000); T_[k]=t
json.dump(T_,open(L+'t.json','w'))
