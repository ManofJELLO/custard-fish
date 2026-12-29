# streaks at 8 to 12 kHz in the pauses: how loud, and which step makes them
from lab import *; from scipy.signal import stft; from enc import Enc; from enc8 import cl
def streak(A): # dB under the speech: 8-12 kHz where nobody speaks (inside the clip, and at its ends), the loudest tenth; share of it that's loud
    r=[]
    for a in A:
        a=np.asarray(a,dtype=np.float64); a=a/np.sqrt((a**2).mean()+1e-12); f,_,X=stft(a,44100,nperseg=1024,noverlap=768); P=np.abs(X)**2; lo=10*np.log10(P[(f>80)&(f<6000)].sum(0)+1e-12); hi=10*np.log10(P[(f>8000)&(f<12000)].sum(0)+1e-12); r.append(hi[lo<np.percentile(lo,95)-38]-np.percentile(lo,95))
    r=np.concatenate(r); return float(np.percentile(r,90)),float((r>-60).mean())
if __name__=='__main__':
    OUT=torch.load(A_+'loop.pt'); Q=torch.load(A_+'cameroon2.pt'); O=torch.load(os.path.expanduser('~/.cache/fsc-vctk/ours4.pt')); pr=lambda n,A:print('%-30s streaks %.0f dB, %.0f%% of the pauses'%(n,*(lambda x:(x[0],100*x[1]))(streak(A))),flush=True)
    V={'F5':style('F5'),'M5':style('M5'),'app British woman':O['gb-f'],'app US man':O['ny-m-more'],'F round 1':Q['F+0.6'],'M round 1':Q['M+0.6'],**{k:OUT[k] for k in('ctell2-26 -room .7 crisp','ctell2-30 -room .7 crisp','alike F -room .7 crisp','alike M -room .7 crisp','room F5 clean','room F5 spoilt','ctell2-30 9','alike F 9')}}
    for n,(s,d) in V.items(): pr(n,[say(s.cpu().reshape(1,50,256),d.cpu().reshape(1,8,16),t) for t in same[:10]])
    for e in('enc8','enc9'):
        E=Enc().to(C); E.load_state_dict(torch.load(A_+e+'.pt')); E.eval()
        for s in('ctell2-26','ctell2-30'):
            with torch.no_grad(): pr(f'recording {s} through {e}',[v.audio(E(cl(k)[None].to(C)))[0].cpu().numpy() for k in [k for k in C_ if k.startswith(s)][:10]])
