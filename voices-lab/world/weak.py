# what "weak" could be: the women side by side on the same English and own sentences - level kept between sentences, body (150-800 Hz), presence (2-5 kHz), noise between harmonics, and life in the melody
import wsteady; wsteady.SD_=(7,8)
from wsteady import *
from scipy.signal import resample_poly
L_=os.path.expanduser('~/.local/share/custard-fish-voices/world/'); G=lambda c,f,k:torch.load((L_ if os.path.exists(L_+c+'/'+f) else W0)+c+'/'+f,weights_only=False)[k]
T_=["The train leaves at ten past seven, so we have plenty of time.","I moved your files to the new folder and made a copy of the old one.","Tomorrow will be mostly sunny, with a light wind in the afternoon.","Nothing came up about that. Shall I search the web?"]
V=[('F5',style('F5')),('app British woman',O4['gb-f'])]+[(c+' F',G(c,'steady.pt','F')) for c in('germany','france','poland') if os.path.exists(L_+c+'/steady.pt')]+[('russia F first search',G('russia','steady.pt','F')),('russia F sent',G('russia','steady-b.pt','F')),('russia F blend',G('russia','made.pt','F away'))]
for n,(s,d) in V:
    A=[a for l in('en',LANG_) for sd in(7,8) for a in talk_(s,d,T_ if l=='en' else T_es[:4],l,seed=sd)]; x=np.concatenate(A); y=resample_poly(x,1,2); sr=22050; N=1024; h=256
    X=np.lib.stride_tricks.sliding_window_view(y,N)[::h]; e=np.sqrt((X**2).mean(1)); on=e>np.percentile(e,95)*.15; X=X[on]; Z=np.abs(np.fft.rfft(X*np.hanning(N),4*N))**2; fr=np.fft.rfftfreq(4*N,1/sr)
    R=np.fft.irfft(np.abs(np.fft.rfft(X*np.hanning(N),2*N))**2)[:,:N]; w=np.fft.irfft(np.abs(np.fft.rfft(np.hanning(N),2*N))**2)[:N]; R=R/R[:,:1]/(w/w[0]+1e-3); lo,hi=sr//420,sr//100; c=R[:,lo:hi]; j=c.argmax(1); per=c.max(1); f0=sr/(j+lo); k=per>.6; med=np.median(f0[k]); k&=(f0>med/1.7)&(f0<med*1.7); st=12*np.log2(f0[k]/med)
    P=Z.mean(0); b=lambda a,c:10*np.log10(P[(fr>=a)&(fr<c)].sum()/P[(fr>=60)&(fr<10000)].sum()); at=lambda i,f:Z[i,max(0,int(f*4*N/sr)-6):int(f*4*N/sr)+7].max(); ix=np.where(k)[0][::3]; H=[10*np.log10(at(i,f0[i])/at(i,2*f0[i])) for i in ix]
    hnr=np.median(10*np.log10(np.clip(per[k],0,.999)/(1-np.clip(per[k],0,.999)))); ends=[20*np.log10(np.sqrt((a[int(len(a)*.7):int(len(a)*.92)]**2).mean())/np.sqrt((a[int(len(a)*.1):int(len(a)*.7)]**2).mean())) for a in A]
    print('%-22s body %.1f low-mid %.1f presence %.1f air %.1f | H1-H2 %.1f voiced %.0f%% harmonics %.1f dB | pitch %.0f melody %.1f st | ends %.1f dB, worst %.1f | raw loudness %.1f | mos %.2f %.2f'%(n,b(150,400),b(400,1500),b(2000,5000),b(5000,10000),np.median(H),100*k.mean(),hnr,med,st.std(),np.mean(ends),min(ends),20*np.log10(e[on].mean()),*mos(A)),flush=True)
