# the scratch the noise score can't hear (it stops at 8 kHz): what's above, while speaking
import sys; from lab import *; from scipy.signal import stft; import pickle
OUT=torch.load(A_+'loop.pt'); Q=torch.load(A_+'cameroon2.pt'); O=torch.load(os.path.expanduser('~/.cache/fsc-vctk/ours4.pt'))
B=[(2000,4000),(4000,6000),(6000,8000),(8000,10000),(10000,12000),(12000,16000),(16000,20000)]
def high(A):
    r=[]
    for a in A:
        a=a/np.sqrt((a**2).mean()+1e-12)*.06; f,_,X=stft(a,44100,nperseg=1024,noverlap=768); P=np.abs(X)**2; b=lambda lo,hi:P[(f>=lo)&(f<hi)].sum(0)
        lowp=b(80,2000); vo=(lowp>np.percentile(lowp,95)*.05)&(b(4000,11000)<lowp*.05); r.append((np.stack([b(*q)[vo]/lowp[vo].mean() for q in B]),))
    X=np.concatenate([q[0] for q in r],1); L=10*np.log10(X+1e-9); return [10*np.log10(x.mean()) for x in X],[float(np.abs(np.diff(l)).mean()) for l in L]
V={'F5':style('F5'),'M5':style('M5'),'app British woman':O['gb-f'],'app US man':O['ny-m-more'],'F round 1':Q['F+0.6'],'M round 1':Q['M+0.6'],**{k:OUT[k] for k in('ctell2-26 8','ctell2-26 -room .7 crisp','ctell2-30 8','ctell2-30 -room .7 crisp','alike F -room .7 crisp','alike M -room .7 crisp')}}
print('level while voiced, dB under the voice:',B)
if __name__=='__main__':
    for n,(s,d) in V.items():
        A=[say(s.cpu().reshape(1,50,256),d.cpu().reshape(1,8,16),t) for t in same[:10]]; l,m=high(A); print('%-26s'%n,*['%6.1f'%x for x in l],'| flicker',*['%4.1f'%x for x in m],flush=True)
    for s in('ctell2-26','ctell2-30'):
        ks=[k for k in C_ if k.startswith(s)][:10]; l,m=high([np.float64(sf.read(A_+f'clean/{k}.wav')[0]) for k in ks]); print('%-26s'%('recording '+s),*['%6.1f'%x for x in l],'| flicker',*['%4.1f'%x for x in m],flush=True)
