# recording -> Supertonic's latent. Taught by Supertonic's own speech (both sides known), then by real clips through the vocoder
import re,glob,time,json,random,soundfile as sf,sys
from gnet import *; import torch.nn as nn,torch.nn.functional as F
from scipy.signal import resample_poly
def melm(n,nm,lo=0,hi=20000):
    f=torch.linspace(0,22050,n//2+1); h=lambda z:2595*math.log10(1+z/700); p=torch.linspace(h(lo),h(hi),nm+2); p=700*(10**(p/2595)-1)
    return torch.clamp(torch.minimum((f-p[:-2,None])/(p[1:-1]-p[:-2])[:,None],(p[2:,None]-f)/(p[2:]-p[1:-1])[:,None]),min=0).to(C)
W={n:torch.hann_window(n).to(C) for n in(512,1024,2048)}; MM={(n,k):melm(n,k) for n,k in((512,64),(1024,100),(2048,128))}
def logmel(a,n,k,hop): # a: B,N -> B,k,N/hop
    s=torch.stft(F.pad(a,(n//2,n//2)),n,hop,n,W[n],center=False,return_complex=True); return torch.log(torch.sqrt(s.real**2+s.imag**2+1e-9).transpose(1,2)@MM[(n,k)].T+1e-4).transpose(1,2)
class Block(nn.Module):
    def __init__(s,d): super().__init__(); s.c=nn.Conv1d(d,d,7,padding=3,groups=d); s.n=nn.LayerNorm(d); s.a=nn.Linear(d,d*3); s.b=nn.Linear(d*3,d); s.g=nn.Parameter(torch.full((d,),.1))
    def forward(s,x): return x+(s.g*s.b(F.gelu(s.a(s.n(s.c(x).transpose(1,2)))))).transpose(1,2)
class Enc(nn.Module):
    def __init__(s,d=384,n=9): super().__init__(); s.i=nn.Conv1d(228,d,7,padding=3); s.b=nn.ModuleList(Block(d) for _ in range(n)); s.n=nn.LayerNorm(d); s.o=nn.Linear(d,24)
    def forward(s,a): # a: B,N with N a multiple of 3072 -> B,144,L (24 numbers for each of six slices, laid out as the vocoder reads them)
        L=a.shape[1]//3072; x=torch.cat([logmel(a,1024,100,512)[:,:,:L*6],logmel(a,2048,128,512)[:,:,:L*6]],1); x=s.i((x+5)/3)
        for b in s.b: x=b(x)
        x=s.o(s.n(x.transpose(1,2))).transpose(1,2); return x.reshape(x.shape[0],24,L,6).permute(0,1,3,2).reshape(x.shape[0],144,L)
def specloss(y,a): return sum((logmel(y,n,k,n//4)-logmel(a,n,k,n//4)).abs().mean() for n,k in MM)/3
def clip(k,rms=None): # a VCTK clip at 44.1 kHz, trimmed to .25 s of quiet at both ends, as loud as Supertonic speaks
    a,sr=sf.read(f'clips/{k}.flac'); a=resample_poly(a,147,160); e=np.sqrt(np.convolve(a*a,np.ones(882)/882,'same')); on=np.flatnonzero(e>e.max()*.03); lo,hi=max(0,on[0]-11025),min(len(a),on[-1]+11025); a=a[lo:hi]; e=e[lo:hi]
    a=a*(.06/np.sqrt((a[e>e.max()*.1]**2).mean())); a=a[:len(a)//3072*3072]; return torch.tensor(a,dtype=torch.float32)
if __name__=='__main__':
    torch.manual_seed(0); random.seed(0); rng=np.random.default_rng(0); v=GVoice(); P=['F1','F2','F3','F4','F5','M1','M2','M3','M4','M5']; S={n:style(n) for n in P}
    x=open(__import__('os').path.expanduser('~/fishsticks_and_custard/docs/DEVELOPING.md')).read()+open(__import__('os').path.expanduser('~/fishsticks_and_custard/README.md')).read(); x=re.sub(r'```.*?```','',x,flags=re.S); x=re.sub(r'[^A-Za-z0-9 ,.\'?!\n-]',' ',x); x=[' '.join(q.split()) for q in re.split(r'(?<=[.?!])\s+|\n\n',x)]; x=[q for q in x if 30<len(q)<130 and q[-1] in '.?!']; random.shuffle(x); print(len(x),'sentences',flush=True)
    m=json.load(open('meta.json')); own=sorted({q[0] for q in m.values()}); D=[]; t0=time.time()
    with torch.no_grad():
        for i in range(700):
            a,b=rng.choice(10,2,replace=False); w=rng.choice([0,.5,rng.random()]); s=S[P[a]][0]*(1-w)+S[P[b]][0]*w; s=s/s.norm(dim=-1,keepdim=True); d=S[P[a]][1]; t=x[i%len(x)] if i%5 else own[i//5%len(own)]
            q=v.secs([t],d)*float(rng.uniform(.85,1.15)); l,_=v.latent([t],s,q,steps=6,seed=i); y=v.audio(l); D.append((l[0].cpu(),y[0,:l.shape[2]*3072].cpu()))
            if i%100==0: print(i,round(time.time()-t0),'s',flush=True)
    print('loudness while speaking',float(np.median([float(y[y.abs()>.02].pow(2).mean().sqrt()) for _,y in D])),'latent std',float(torch.cat([l for l,_ in D],1).std()))
    torch.save(D,'synth.pt'); H=D[:30]; D=D[30:]; R=[clip(k) for k in sorted(m)]; HR=R[::40]; R=[r for i,r in enumerate(R) if i%40]
    e=Enc().to(C); N=9000; o=torch.optim.AdamW(e.parameters(),4e-4,betas=(.8,.99)); sch=torch.optim.lr_scheduler.OneCycleLR(o,4e-4,N,pct_start=.05); t0=time.time(); K=12
    def crop(l,y,K):
        L=l.shape[1]
        if L<K: l=F.pad(l,(0,K-L)); y=F.pad(y,(0,(K-L)*3072)); return l,y,torch.arange(K)<L
        b=random.randrange(L-K+1); return l[:,b:b+K],y[b*3072:(b+K)*3072],torch.ones(K,dtype=torch.bool)
    for it in range(N):
        bt=[crop(*random.choice(D),K) for _ in range(16)]; l=torch.stack([b[0] for b in bt]).to(C); y=torch.stack([b[1] for b in bt]).to(C); mk=torch.stack([b[2] for b in bt]).to(C); g=torch.tensor(10**(rng.uniform(-3,3,(16,1))/20),dtype=torch.float32).to(C) if False else 1
        z=e(y*g+torch.randn_like(y)*1e-4*random.random()); keep=mk.clone(); keep[:,0]=keep[:,-1]=False; loss=((z-l).abs()*keep[:,None]).sum()/(keep.sum()*144); tot=loss*3
        if it>2500 and it%2==0:
            r=[]
            for _ in range(4): a=random.choice(R); b=random.randrange(max(1,len(a)//3072-K+1))*3072; a=a[b:b+K*3072]; r.append(F.pad(a,(0,K*3072-len(a))))
            r=torch.stack(r).to(C); yy=v.audio(e(r)); tot=tot+.3*specloss(yy[:,3072:-3072],r[:,3072:-3072])
        o.zero_grad(); tot.backward(); nn.utils.clip_grad_norm_(e.parameters(),1.); o.step(); sch.step()
        if it%1000==0 or it==N-1:
            with torch.no_grad():
                er=np.mean([float((e(y[None].to(C))[0]-l.to(C)).pow(2).mean().sqrt()) for l,y in H]); sd=np.mean([float(l.std()) for l,_ in H]); a=np.mean([float(specloss(v.audio(e(r[None].to(C))),r[None].to(C))) for r in HR]); c=np.mean([float(specloss(v.audio(e(y[None].to(C))),y[None].to(C))) for l,y in H])
            print(it,'latent off by %.3f of %.3f | sound off: own %.3f real %.3f'%(er,sd,c,a),round(time.time()-t0),'s',flush=True); torch.save(e.state_dict(),'enc.pt')
