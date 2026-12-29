import json,sys,math,numpy as np,onnxruntime as ort,re,unicodedata
from scipy.signal import stft
from multiprocessing import Pool
S=__import__('os').path.expanduser('~/.cache/fsc-vctk/steer/'); A=__import__('os').path.expanduser('~/.local/share/fsc/models/supertonic-3/')
N=['F1','F2','F3','F4','F5','M1','M2','M3','M4','M5']
V={}
for n in N:
    j=json.load(open(A+n+'.json')); V[n]=(np.array(j['style_ttl']['data'],np.float32),np.array(j['style_dp']['data'],np.float32))
unit=lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True)
def mix(w):
    return tuple(unit(sum(a*V[n][k] for a,n in zip(w,N))).astype(np.float32) for k in (0,1))
SS=None
def init():
    global SS,IDX
    o=ort.SessionOptions(); o.intra_op_num_threads=2; o.add_session_config_entry('session.intra_op.allow_spinning','0')
    SS={n:ort.InferenceSession(A+n+'.onnx',o,providers=['CPUExecutionProvider']) for n in('duration_predictor','text_encoder','vector_estimator','vocoder')}
    IDX=json.load(open(A+'unicode_indexer.json'))
TEXT=["I found three files that match, and the newest is the report from last Thursday.","The weather should stay dry until the evening, though it will be cold in the morning."]
def say(style,text,steps=5,seed=1):
    t='<en>'+unicodedata.normalize('NFKD',text)+'</en>'; ids=np.array([[IDX[ord(c)] for c in t]],np.int64); m=np.ones((1,1,ids.shape[1]),np.float32)
    ttl,dp=style
    dur=float(np.ravel(SS['duration_predictor'].run(None,{'text_ids':ids,'style_dp':dp,'text_mask':m})[0])[0])/1.05
    emb=SS['text_encoder'].run(None,{'text_ids':ids,'style_ttl':ttl,'text_mask':m})[0]
    L=math.ceil(dur*44100/3072); x=np.random.default_rng(seed).standard_normal((1,144,L)).astype(np.float32); lm=np.ones((1,1,L),np.float32)
    for i in range(steps):
        x=SS['vector_estimator'].run(None,{'noisy_latent':x,'text_emb':emb,'style_ttl':ttl,'text_mask':m,'latent_mask':lm,'current_step':np.array([i],np.float32),'total_step':np.array([steps],np.float32)})[0]
    return np.ravel(SS['vocoder'].run(None,{'latent':x})[0])[:int(dur*44100)]
def measure(a):
    e=np.sqrt(np.convolve(a*a,np.ones(882)/882,'same')); on=np.flatnonzero(e>e.max()*.03); a=a[on[0]:on[-1]]; secs=len(a)/44100
    b=a[::4]; sr=11025; W=512; H=110; fr=np.lib.stride_tricks.sliding_window_view(b,W)[::H]*np.hanning(W)
    r=np.fft.irfft(np.abs(np.fft.rfft(fr,2048))**2)[:,:W]; w=np.fft.irfft(np.abs(np.fft.rfft(np.hanning(W),2048))**2)[:W]
    r=r/(r[:,:1]+1e-9)/(w/w[0]+1e-3); lo,hi=sr//400,sr//60; k=r[:,lo:hi].argmax(1); pk=r[:,lo:hi].max(1); en=(fr**2).sum(1); v=(pk>.6)&(en>en.max()*.01)
    # the shortest lag nearly as good, against octave errors
    f=[]
    for i in np.flatnonzero(v):
        q=r[i,lo:hi]; c=[j for j in range(1,len(q)-1) if q[j]>=q[j-1] and q[j]>=q[j+1] and q[j]>.9*pk[i]]; f.append(sr/(lo+(c[0] if c else k[i])))
    f=np.array(f); st=12*np.log2(f/np.median(f)); 
    F,_,Z=stft(a,44100,nperseg=2048); P=(np.abs(Z)**2).mean(1); s=(F>100)&(F<10000); 
    tilt=10*np.log10(P[(F>2000)&(F<8000)].sum()/P[(F>100)&(F<1000)].sum())
    return [12*np.log2(np.median(f)/100), np.percentile(st,90)-np.percentile(st,10), tilt, secs, 10*np.log10(np.mean(np.clip(pk[v],0,.99)/(1-np.clip(pk[v],0,.99))))]
M=['pitch (semitones over 100 Hz)','melody (range, semitones)','brightness (dB)','length (s)','clearness (dB)']
def job(style): return np.mean([measure(say(style,t)) for t in TEXT],0)
