# the recording -> latent step for 16 kHz recordings: hears nothing over 8 kHz, gives the latent of the whole sound
import sys,os,random,time; sys.path[:0]=[os.path.expanduser('~/.cache/fsc-vctk'),os.path.expanduser('~/.cache/fsc-aaf')]
import torch; torch.cuda.set_per_process_memory_fraction(5*2**30/torch.cuda.get_device_properties(0).total_memory)
from enc import *; from lean import LVoice; from spk import TX
A_=os.path.expanduser('~/.cache/fsc-aaf/'); P=['F1','F2','F3','F4','F5','M1','M2','M3','M4','M5']
def low(y): return resample_poly(resample_poly(np.asarray(y,dtype=np.float64),160,441),441,160)[:len(y)].astype('f')
import gc
h16=lambda y:(y.clamp(-.999,.999)*32767).round().short(); f32=lambda y:y.float()/32767
def nice(t): t=t.strip(); return t[0].upper()+t[1:]+('' if t[-1] in '.?!' else '.')
def cl(k): # as t_clean.cl: with as much silence around it as the ready voices leave
    a,_=sf.read(A_+f'clean/{k}.wav'); e=np.sqrt(np.convolve(a*a,np.ones(882)/882,'same')); on=np.flatnonzero(e>e.max()*.03); lo,hi=on[0],on[-1]; fade=np.minimum(1,np.minimum((np.arange(len(a))-lo+2646)/1764,(hi+4410-np.arange(len(a)))/1764)).clip(0,1)
    a=(a*fade)[max(0,lo-2646):hi+4410]; y=np.zeros(math.ceil((hi-lo+int(.96*44100))/3072)*3072); p=int(.43*44100)-min(lo,2646); y[p:p+len(a)]=a; return torch.tensor(low(y)+np.random.default_rng(0).standard_normal(len(y))*3e-5,dtype=torch.float32)
if __name__=='__main__':
    if os.path.exists(A_+'synth8.pt'): pass
    torch.manual_seed(0); random.seed(0); rng=np.random.default_rng(0); v=LVoice(); S={n:style(n) for n in P}; x=sorted({nice(t) for t in TX.values() if 25<len(t)<110 and re.fullmatch(r"[a-zà-ÿœ' -]+",t)}); random.shuffle(x); print(len(x),'French sentences',flush=True); D=[]; t0=time.time(); ids=v.ids
    v.ids=lambda t,lang='fr':ids(t,lang)
    with torch.no_grad():
        for i in range(560):
            a,b=rng.choice(10,2,replace=False); w=rng.choice([0,.5,rng.random()]); s=S[P[a]][0]*(1-w)+S[P[b]][0]*w; s=s/s.norm(dim=-1,keepdim=True); t=x[i%len(x)]; q=v.secs([t],S[P[a]][1])*float(rng.uniform(.85,1.2)); l,_=v.latent([t],s,q,steps=8,seed=i); y=v.audio(l)[0,:l.shape[2]*3072].cpu(); D.append((l[0].cpu(),h16(y),h16(torch.tensor(low(y.numpy())))))
            if i%140==0: print(i,round(time.time()-t0),'s',flush=True)
    torch.save(D,A_+'synth8.pt')
    for l,y in torch.load('synth.pt',mmap=True)[:250]: y=y.clone(); D.append((l.clone(),h16(y),h16(torch.tensor(low(y.numpy())))))
    gc.collect()
    H=D[:24]; D=D[24:]; ks=sorted(f[:-4] for f in os.listdir(A_+'clean') if f.endswith('.wav')); R=[h16(cl(k)) for k in ks]; HR=R[::40]; R=[r for i,r in enumerate(R) if i%40]
    e=Enc().to(C); e.load_state_dict(torch.load('enc.pt')); N=6000; o=torch.optim.AdamW(e.parameters(),3e-4,betas=(.8,.99)); sch=torch.optim.lr_scheduler.OneCycleLR(o,3e-4,N,pct_start=.05); t0=time.time(); K=12; M8={(n,k):melm(n,k,0,7400) for n,k in((512,48),(1024,80),(2048,100))}; W_=W
    def lm8(a,n,k,hop): s=torch.stft(F.pad(a,(n//2,n//2)),n,hop,n,W_[n],center=False,return_complex=True); return torch.log(torch.sqrt(s.real**2+s.imag**2+1e-9).transpose(1,2)@M8[(n,k)].T+1e-4)
    spec8=lambda y,a:sum((lm8(y,n,k,n//4)-lm8(a,n,k,n//4)).abs().mean() for n,k in M8)/3
    def crop(l,y):
        y=f32(y)
        L=l.shape[1]
        if L<K: return F.pad(l,(0,K-L)),F.pad(y,(0,(K-L)*3072)),torch.arange(K)<L
        b=random.randrange(L-K+1); return l[:,b:b+K],y[b*3072:(b+K)*3072],torch.ones(K,dtype=torch.bool)
    for it in range(N):
        bt=[crop(q[0],q[2]) for q in random.choices(D,k=16)]; l,y=[torch.stack([b[i] for b in bt]).to(C) for i in(0,1)]; keep=torch.stack([b[2] for b in bt]).to(C); keep[:,0]=keep[:,-1]=False
        z=e(y+torch.randn_like(y)*1e-4*random.random()); tot=3*((z-l).abs()*keep[:,None]).sum()/(keep.sum()*144)
        if it>800 and it%2==0:
            r=[]
            for _ in range(4): a=f32(random.choice(R)); b=random.randrange(max(1,len(a)//3072-K+1))*3072; a=a[b:b+K*3072]; r.append(F.pad(a,(0,K*3072-len(a))))
            r=torch.stack(r).to(C); tot=tot+.3*spec8(v.audio(e(r))[:,3072:-3072],r[:,3072:-3072])
        o.zero_grad(); tot.backward(); nn.utils.clip_grad_norm_(e.parameters(),1.); o.step(); sch.step()
        if it%1000==0 or it==N-1:
            with torch.no_grad(): er=np.mean([float((e(f32(q[2])[None].to(C))[0]-q[0].to(C)).pow(2).mean().sqrt()) for q in H]); own=np.mean([float(specloss(v.audio(e(f32(q[2])[None].to(C))),f32(q[1])[None].to(C))) for q in H]); real=np.mean([float(spec8(v.audio(e(f32(r)[None].to(C))),f32(r)[None].to(C))) for r in HR])
            print(it,'latent off by %.3f | whole sound off %.3f | real, under 7.4k %.3f'%(er,own,real),round(time.time()-t0),'s',flush=True); torch.save(e.state_dict(),A_+'enc8.pt')
