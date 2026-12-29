# enc8 taught to hear past noise, echo and what noise removal leaves behind: whatever's done to the sound, the answer is the clean latent
import sys,os; sys.path[:0]=[os.path.expanduser('~/.cache/fsc-vctk'),os.path.expanduser('~/.cache/fsc-aaf')]
from enc8 import *; from enc8 import h16,f32; from scipy.signal import fftconvolve; import clean as K
def colour(n,r): # noise of a random tone
    f=np.fft.rfftfreq(n,1/44100); X=np.fft.rfft(r.standard_normal(n))*np.maximum(f,60)**-r.uniform(0,1.2); x=np.fft.irfft(X,n); return x/x.std()
def spoil(y,r):
    y=np.asarray(y,dtype=np.float64); sp=np.sqrt((y[np.abs(y)>.02]**2).mean()+1e-9)
    if r.random()<.6: n=int(44100*r.uniform(.05,.4)); h=r.standard_normal(n)*np.exp(-6.9*np.arange(n)/n); h*=10**(-r.uniform(8,22)/20)/np.sqrt((h**2).sum()); h[0]=1; y=fftconvolve(y,h)[:len(y)]
    return y+colour(len(y),r)*sp*10**(-r.uniform(18,48)/20)
def cleaned(y): # as the recordings are cleaned: what's left behind is what the voices picked up
    X=K.spec(y); e=(np.abs(X)**2).sum(1); q=np.abs(X[np.argsort(e)[:max(4,len(e)//10)]])**2; return K.back(K.denoise(X,np.median(q,0)/np.log(2)),len(y))
if __name__=='__main__':
    torch.manual_seed(0); random.seed(0); r=np.random.default_rng(0); v=LVoice(); t0=time.time(); S=[]
    for l,y,z in torch.load(A_+'synth8.pt',mmap=True): S.append((l.clone(),y.clone()))
    for l,y in torch.load('synth.pt',mmap=True)[:200]: S.append((l.clone(),h16(y.clone())))
    D=[]
    for l,y in S: a=f32(y).numpy(); b=spoil(a,r); D.append((l,[h16(torch.tensor(low(q).copy())) for q in(a,b,cleaned(b))]))
    del S; gc.collect(); print(len(D),'clips',round(time.time()-t0),'s',flush=True); H=D[:24]; D=D[24:]
    ks=sorted(f[:-4] for f in os.listdir(A_+'clean') if f.endswith('.wav'))[::3]; R=[h16(cl(k)) for k in ks]; W_=W; M8={(n,k):melm(n,k,0,7400) for n,k in((512,48),(1024,80),(2048,100))}
    def lm8(a,n,k,hop): s=torch.stft(F.pad(a,(n//2,n//2)),n,hop,n,W_[n],center=False,return_complex=True); return torch.log(torch.sqrt(s.real**2+s.imag**2+1e-9).transpose(1,2)@M8[(n,k)].T+1e-4)
    spec8=lambda y,a:sum((lm8(y,n,k,n//4)-lm8(a,n,k,n//4)).abs().mean() for n,k in M8)/3
    e=Enc().to(C); e.load_state_dict(torch.load(A_+'enc8.pt')); N=7000; o=torch.optim.AdamW(e.parameters(),3e-4,betas=(.8,.99)); sch=torch.optim.lr_scheduler.OneCycleLR(o,3e-4,N,pct_start=.05); K_=12; t0=time.time()
    def crop(l,y):
        y=f32(y); L=l.shape[1]
        if L<K_: return F.pad(l,(0,K_-L)),F.pad(y,(0,(K_-L)*3072)),torch.arange(K_)<L
        b=random.randrange(L-K_+1); return l[:,b:b+K_],y[b*3072:(b+K_)*3072],torch.ones(K_,dtype=torch.bool)
    for it in range(N):
        bt=[crop(l,random.choice(y)) for l,y in random.choices(D,k=16)]; l,y=[torch.stack([b[i] for b in bt]).to(C) for i in(0,1)]; keep=torch.stack([b[2] for b in bt]).to(C); keep[:,0]=keep[:,-1]=False
        tot=3*((e(y)-l).abs()*keep[:,None]).sum()/(keep.sum()*144)
        if it%4==0:
            q=[]
            for _ in range(4): a=f32(random.choice(R)); b=random.randrange(max(1,len(a)//3072-K_+1))*3072; a=a[b:b+K_*3072]; q.append(F.pad(a,(0,K_*3072-len(a))))
            q=torch.stack(q).to(C); tot=tot+.1*spec8(v.audio(e(q))[:,3072:-3072],q[:,3072:-3072])
        o.zero_grad(); tot.backward(); nn.utils.clip_grad_norm_(e.parameters(),1.); o.step(); sch.step()
        if it%1000==0 or it==N-1:
            with torch.no_grad(): er=[np.mean([float((e(f32(y[i])[None].to(C))[0]-l.to(C)).pow(2).mean().sqrt()) for l,y in H]) for i in range(3)]
            print(it,'latent off by: clean %.3f noisy %.3f noisy then cleaned %.3f'%tuple(er),round(time.time()-t0),'s',flush=True); torch.save(e.state_dict(),A_+'enc9.pt')
