# hiss between the voice's harmonics, and short bursts up high while a vowel sounds
from scratch import *; from meas import hiss,BAND
from scipy.signal import butter,sosfiltfilt
def bursts(A,lo=5000,hi=16000): # a second: moments of 4 ms that stand 9 dB out of the 60 ms around them, while the voice sounds
    so=butter(6,[lo,hi],'band',fs=44100,output='sos'); sl=butter(4,[80,1500],'band',fs=44100,output='sos'); n=0; T=0; lv=[]
    for a in A:
        a=a/np.sqrt((a**2).mean()+1e-12)*.06; h=176; m=len(a)//h; e=lambda s:(sosfiltfilt(s,a)[:m*h].reshape(m,h)**2).mean(1); H=10*np.log10(e(so)+1e-10); L=np.convolve(e(sl),np.ones(7)/7,'same'); on=L>np.percentile(L,95)*.08
        W_=15; md=np.array([np.median(H[max(0,i-W_//2):i+W_//2+1]) for i in range(m)]); up=(H>md+9)&on; n+=int((up[1:]&~up[:-1]).sum()); T+=on.sum()*h/44100; lv.append(H[on])
    return n/T,float(np.percentile(np.concatenate(lv),50))
if __name__=='__main__':
    def row(n,A): z=np.concatenate([hiss(np.asarray(a,dtype=np.float64)) for a in A]); b=bursts(A); print('%-28s'%n,'harmonics over hiss',*['%5.1f'%x for x in np.median(z,0)],'worst tenth',*['%5.1f'%x for x in np.percentile(z,10,axis=0)],'| bursts a second %.2f, level up high %.1f'%b,flush=True)
    print(BAND)
    for n,(s,d) in V.items(): row(n,[say(s.cpu().reshape(1,50,256),d.cpu().reshape(1,8,16),t) for t in same[:12]])
    for s in('ctell2-26','ctell2-30'): row('recording '+s,[np.float64(sf.read(A_+f'clean/{k}.wav')[0]) for k in C_ if k.startswith(s)][:12])
