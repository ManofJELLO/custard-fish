# crispness: hiss between the harmonics, by band; tone balance; how sharply sounds start; s/sh
import numpy as np,soundfile as sf,sys,glob
from scipy.signal import get_window,resample_poly
SR=44100
def f0(a): # autocorrelation on 40 ms
    n=1764; h=441; F=np.lib.stride_tricks.sliding_window_view(np.pad(a,(n//2,n)),n)[::h]; w=np.hanning(n); X=np.fft.rfft(F*w,4096); X[:,int(1200*4096/SR):]*=.05; r=np.fft.irfft(np.abs(X)**2)[:,:n]; r0=np.fft.irfft(np.abs(np.fft.rfft(w,4096))**2)[:n]
    r=r/(r[:,:1]+1e-12)/(r0/r0[0]+1e-3); lo,hi=int(SR/330),int(SR/65); q=r[:,lo:hi]; k=q.argmax(1); return SR/(k+lo),q.max(1),np.sqrt((F**2).mean(1))
BAND=[(0,1000),(1000,2000),(2000,4000),(4000,8000)]
def hiss(a): # pitch-synchronous-ish: energy at harmonics against midway between them, 60 ms windows, voiced steady frames
    f,c,e=f0(a); N=2646; w=get_window('blackmanharris',N); out=[]
    for i in range(3,len(f)-3):
        g=f[i-2:i+3]
        if c[i]<.8 or e[i]<np.percentile(e,95)*.2 or g.max()/g.min()>1.04: continue
        s=i*441-N//2
        if s<0 or s+N>len(a): continue
        P=np.abs(np.fft.rfft(a[s:s+N]*w,16384))**2; fr=SR/16384; row=[]
        for lo,hi in BAND:
            H=M=0
            for k in range(max(1,int(lo/f[i])),int(hi/f[i])):
                x=k*f[i]; b=int(.18*f[i]/fr); p=int(x/fr); H+=P[max(0,p-b):p+b+1].max(); q=int((x+f[i]/2)/fr); M+=np.median(P[q-b//2:q+b//2+1])
            row.append(10*np.log10((H+1e-12)/(M+1e-12)))
        out.append(row)
    return np.array(out).reshape(-1,len(BAND))
def ltas(a):
    N=2048; F=np.lib.stride_tricks.sliding_window_view(a,N)[::512]*np.hanning(N); P=np.abs(np.fft.rfft(F))**2; e=P.sum(1); P=P[e>np.percentile(e,95)*.02]; f=np.fft.rfftfreq(N,1/SR); m=P.mean(0); b=lambda lo,hi:m[(f>=lo)&(f<hi)].sum(); t=b(80,16000)
    return [10*np.log10(b(*q)/t) for q in((80,500),(500,1000),(1000,2000),(2000,4000),(4000,8000),(8000,12000),(12000,16000))]
def sharp(a): # movement of the level in time (4 to 30 Hz) in the bands that carry consonants
    N=512; F=np.lib.stride_tricks.sliding_window_view(a,N)[::110]*np.hanning(N); P=np.abs(np.fft.rfft(F))**2; f=np.fft.rfftfreq(N,1/SR); r=[]
    for lo,hi in((1000,3000),(3000,8000)):
        e=np.sqrt(P[:,(f>=lo)&(f<hi)].sum(1)); on=e.mean(); d=10*np.log10(np.maximum(e**2,(np.percentile(e,95)*10**-2.5)**2)); r.append(np.percentile(np.abs(d[4:]-d[:-4]),90))
    return r
def contrast(a): # peaks against valleys of the spectrum's outline: how clearly the vowels' formants stand out
    N=1024; F=np.lib.stride_tricks.sliding_window_view(a,N)[::441]*np.hanning(N); X=np.abs(np.fft.rfft(F,2048)); e=(X**2).sum(1); X=X[e>np.percentile(e,95)*.1]; c=np.fft.irfft(np.log(X+1e-6)); c[:,60:-60]=0; L=np.fft.rfft(c).real[:,int(300*2048/SR):int(5000*2048/SR)]; x=np.arange(L.shape[1]); L=L-np.array([np.polyval(np.polyfit(x,l,1),x) for l in L]); return 8.686*L.std(1).mean()
def all_(files):
    A=[sf.read(f)[0] for f in files]; A=[a/np.sqrt((a**2).mean())*.06 for a in A]; H=np.concatenate([hiss(a) for a in A]); return [*np.median(H,0),*np.mean([ltas(a) for a in A],0),*np.mean([sharp(a) for a in A],0),np.mean([contrast(a) for a in A])]
if __name__=='__main__':
    print('%-22s harmonics over hiss, dB 0-1k 1-2k 2-4k 4-8k | level by band <.5k .5-1k 1-2k 2-4k 4-8k 8-12k 12-16k | sharp 1-3k 3-8k | formants'%'')
    for v in('BritishWoman','NewYorkWoman','BritishMan','NewYorkMan'):
        for d in sys.argv[1:]:
            r=all_(sorted(glob.glob(f'{d}/en-{v}-*.wav'))); print('%-14s%-8s'%(v,d),*['%6.1f'%x for x in r[:4]],'|',*['%6.1f'%x for x in r[4:11]],'|',*['%5.1f'%x for x in r[11:13]],'| %.2f'%r[13],flush=True)
