# how firm a voice is: harmonics against the noise between them (dB) and the share of speech that is voiced. Approved women: 13.5-17 dB, 72-82 %
import numpy as np
from scipy.signal import resample_poly
def firm(A):
    x=np.concatenate(A); y=resample_poly(x,1,2); sr=22050; N=1024; X=np.lib.stride_tricks.sliding_window_view(y,N)[::256]; e=np.sqrt((X**2).mean(1)); X=X[e>np.percentile(e,95)*.15]; W=np.hanning(N); ac=lambda q:np.fft.irfft(np.abs(np.fft.rfft(q,2*N))**2)[...,:N]
    R=ac(X*W); w=ac(W); R=R/R[:,:1]/(w/w[0]+1e-3); lo,hi=sr//420,sr//100; c=R[:,lo:hi]; j=c.argmax(1); per=np.clip(c.max(1),0,.999); f0=sr/(j+lo); k=per>.6; med=np.median(f0[k]); k&=(f0>med/1.7)&(f0<med*1.7); q=per[k]
    return float(np.median(10*np.log10(q/(1-q)))),float(100*k.mean())
