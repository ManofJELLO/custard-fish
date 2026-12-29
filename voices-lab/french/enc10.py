# enc8 told not to make up treble where the recording is quiet; and pauses given the silence Supertonic itself leaves
import sys,os; sys.path[:0]=[os.path.expanduser('~/.cache/fsc-vctk'),os.path.expanduser('~/.cache/fsc-aaf')]
from enc8 import *; from enc8 import h16,f32
FR=3072
def quiet_frames(y,db=-38): # 70 ms frames in which nothing is said, by 80 to 6000 Hz
    y=torch.as_tensor(y,dtype=torch.float32); S=torch.stft(F.pad(y,(512,512)),1024,256,1024,torch.hann_window(1024),center=False,return_complex=True).abs()**2; e=10*torch.log10(S[2:140].sum(0)+1e-12); ref=torch.quantile(e,.95); n=len(y)//FR; e=e[:n*12]; e=F.pad(e,(0,n*12-len(e)),value=-120.); return (e.view(n,12).amax(1)<ref+db),ref
def silence(): # runs of latents from Supertonic's own pauses
    f=A_+'silence.pt'
    if os.path.exists(f): return torch.load(f)
    R=[]
    for l,y in[(l.clone(),f32(y.clone())) for l,y,z in torch.load(A_+'synth8.pt',mmap=True)]:
        q,_=quiet_frames(y,-45); q=q[:l.shape[1]]; i=0
        while i<len(q):
            j=i
            while j<len(q) and q[j]: j+=1
            if j-i>=3: R.append((l[:,i:j],i==0,j==len(q)))
            i=j+1
    torch.save(R,f); return R
def hush(l,y,R,r): # l [1,144,L]
    q,_=quiet_frames(y); q=q[:l.shape[2]].tolist(); l=l.clone(); i=0; L=len(q); mid=[x for x,a,b in R if not a and not b] or [x for x,a,b in R]; first=[x for x,a,b in R if a]; last=[x for x,a,b in R if b]
    while i<L:
        j=i
        while j<L and q[j]: j+=1
        if j>i:
            lib=first if i==0 else last if j==L else mid; x=lib[r.integers(len(lib))].to(l.device); n=j-i
            if x.shape[1]<n: x=x.repeat(1,n//x.shape[1]+1)
            l[0,:,i:j]=x[:,-n:] if i==0 else x[:,:n]
        i=j+1
    return l
if __name__=='__main__':
    torch.manual_seed(0); random.seed(0); v=LVoice(); D=[(l.clone(),y.clone()) for l,y,z in torch.load(A_+'synth8.pt',mmap=True)]+[(l.clone(),h16(torch.tensor(low(f32(h16(y.clone())).numpy()).copy()))) for l,y in torch.load('synth.pt',mmap=True)[:200]]; gc.collect(); H=D[:24]; D=D[24:]
    ks=sorted(f[:-4] for f in os.listdir(A_+'clean') if f.endswith('.wav'))[::3]; Rr=[h16(cl(k)) for k in ks]; W_=W; M8={(n,k):melm(n,k,0,7400) for n,k in((512,48),(1024,80),(2048,100))}
    def lm8(a,n,k,hop): s=torch.stft(F.pad(a,(n//2,n//2)),n,hop,n,W_[n],center=False,return_complex=True); return torch.log(torch.sqrt(s.real**2+s.imag**2+1e-9).transpose(1,2)@M8[(n,k)].T+1e-4)
    spec8=lambda y,a:sum((lm8(y,n,k,n//4)-lm8(a,n,k,n//4)).abs().mean() for n,k in M8)/3
    def pw(a): s=torch.stft(F.pad(a,(512,512)),1024,256,1024,W_[1024],center=False,return_complex=True); return s.real**2+s.imag**2
    def scratch(y,a): # 8 to 16 kHz of what's made, where the recording is quiet
        P=pw(a)[:,2:140].sum(1); e=10*torch.log10(P+1e-9); ref=torch.quantile(e,.95,dim=1,keepdim=True); q=e<ref-38; hi=10*torch.log10(pw(y)[:,186:372].sum(1)+1e-9); return (F.relu(hi-ref+72)*q).sum()/(q.sum()+1)/10,((hi-ref>-60)&q).sum()/(q.sum()+1)
    e=Enc().to(C); e.load_state_dict(torch.load(A_+'enc8.pt')); N=3000; o=torch.optim.AdamW(e.parameters(),2e-4,betas=(.8,.99)); sch=torch.optim.lr_scheduler.OneCycleLR(o,2e-4,N,pct_start=.05); K_=12; t0=time.time(); sc_=[]
    def crop(l,y):
        y=f32(y); L=l.shape[1]
        if L<K_: return F.pad(l,(0,K_-L)),F.pad(y,(0,(K_-L)*3072)),torch.arange(K_)<L
        b=random.randrange(L-K_+1); return l[:,b:b+K_],y[b*3072:(b+K_)*3072],torch.ones(K_,dtype=torch.bool)
    for it in range(N):
        bt=[crop(l,y) for l,y in random.choices(D,k=16)]; l,y=[torch.stack([b[i] for b in bt]).to(C) for i in(0,1)]; keep=torch.stack([b[2] for b in bt]).to(C); keep[:,0]=keep[:,-1]=False
        tot=3*((e(y)-l).abs()*keep[:,None]).sum()/(keep.sum()*144)
        if it%2==0:
            q=[]
            for _ in range(4): a=f32(random.choice(Rr)); b=random.randrange(max(1,len(a)//3072-K_+1))*3072; a=a[b:b+K_*3072]; q.append(F.pad(a,(0,K_*3072-len(a))))
            q=torch.stack(q).to(C); z=v.audio(e(q)); s,share=scratch(z[:,3072:-3072],q[:,3072:-3072]); sc_.append(float(share)); tot=tot+.1*spec8(z[:,3072:-3072],q[:,3072:-3072])+.15*s
        o.zero_grad(); tot.backward(); nn.utils.clip_grad_norm_(e.parameters(),1.); o.step(); sch.step()
        if it%500==0 or it==N-1:
            with torch.no_grad(): er=np.mean([float((e(f32(y)[None].to(C))[0]-l.to(C)).pow(2).mean().sqrt()) for l,y in H])
            print(it,'latent off by %.3f, scratchy pauses %.0f%%'%(er,100*np.mean(sc_[-200:])),round(time.time()-t0),'s',flush=True); torch.save(e.state_dict(),A_+'enc10.pt')
