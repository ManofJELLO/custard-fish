# both halves of the vector estimator (with and without what guides it) in torch, and data to solve against
import sys,os,json,math,unicodedata,struct,torch,numpy as np
sys.path.insert(0,__import__('os').path.expanduser('~/.cache/fsc-vctk')); import gnet; from gnet import *; import lean; from lean import Lean,HEAD
# On 2026-12-27 a run without this took all 16 GB of the card and the desktop crashed for want of a frame.
CAP=float(os.environ.get('FAST_GB','5'))
torch.cuda.set_per_process_memory_fraction(CAP*2**30/torch.cuda.get_device_properties(0).total_memory)
def _guard(): # stops this job, whoever is using the memory
    import threading,time
    def f():
        while True:
            free,all_=torch.cuda.mem_get_info()
            if free<3*2**30: print(f'STOPPED: only {free/2**30:.1f} GB of the card left',flush=True); os._exit(9)
            time.sleep(.25)
    threading.Thread(target=f,daemon=True).start()
_guard()
def tidy():
    if torch.cuda.memory_reserved()>.6*CAP*2**30: torch.cuda.empty_cache()
class Both(Lean):
    def __init__(s):
        super().__init__('vector_estimator',cut=False); need={HEAD}; keep=[]
        for q in reversed(s.nodes):
            if any(o in need for o in q[2]): keep.append(q); need|=set(q[1])
        s.nodes=keep[::-1]; s.outs=[HEAD]; s.last={}
        for i,(o,a,b,c) in enumerate(s.nodes):
            for x in a: s.last[x]=i
    def __call__(s,**kw):
        key=tuple((k,tuple(v.shape)) for k,v in kw.items())
        if key not in s.fold: s.fold.clear() # each size kept its own tables: 4.9 GB after a few dozen
        return super().__call__(**kw)
OWN={'BritishWoman','BritishMan','NewYorkWoman','NewYorkMan'}
def voice(n):
    if n in OWN:
        a=torch.from_numpy(np.fromfile(__import__('os').path.expanduser(f'~/fsc-supertonic/crates/fsc-audio/voices/{n}.f32'),'<f4').copy()); return a[:12800].reshape(1,50,256),a[12800:].reshape(1,8,16)
    return style(n)
class Say:
    def __init__(s): s.d,s.t,s.o=[GNet(n) for n in('duration_predictor','text_encoder','vocoder')]; s.v=Both(); s.idx=json.load(open(A+'unicode_indexer.json'))
    def item(s,lang,text,vn,seed=1):
        with torch.no_grad():
            x=[s.idx[ord(c)] for c in f'<{lang}>'+unicodedata.normalize('NFKD',text)+f'</{lang}>' if ord(c)<len(s.idx)]; i=torch.tensor([[q for q in x if q>=0]]).to(C); m=torch.ones(1,1,i.shape[1],device=C); ttl,dp=[q.to(C) for q in voice(vn)]
            secs=float(s.d(text_ids=i,style_dp=dp,text_mask=m).reshape(-1)[0])/1.05; emb=s.t(text_ids=i,style_ttl=ttl,text_mask=m); L=math.ceil(secs*44100/3072)
            z=torch.randn(1,144,L,generator=torch.Generator().manual_seed(seed)).to(C)
        return dict(lang=lang,text=text,voice=vn,secs=secs,emb=emb,ttl=ttl,m=m,lm=torch.ones(1,1,L,device=C),z=z)
    def cu(s,q,x,t): # -> with, without
        t=t.reshape(1) if torch.is_tensor(t) else torch.full((1,),float(t),device=C)
        y=s.v(noisy_latent=x,text_emb=q['emb'],style_ttl=q['ttl'],text_mask=q['m'],latent_mask=q['lm'],current_step=t,total_step=torch.ones(1,device=C)); return y[:1],y[1:]
    def ref(s,q,n=64):
        with torch.no_grad():
            x=q['z']
            for k in range(n): c,u=s.cu(q,x,k/n); x=x+(4*c-3*u)/n
        return x
    def sound(s,x):
        with torch.no_grad(): return s.o(latent=x).reshape(-1)
W=torch.hann_window(2048,device=C)
def _mel(n=100,lo=60,hi=16000):
    f=torch.arange(1025)*44100/2048; h=lambda z:2595*math.log10(1+z/700); p=700*(10**(torch.linspace(h(lo),h(hi),n+2)/2595)-1); return torch.stack([torch.clamp(torch.minimum((f-p[i])/(p[i+1]-p[i]),(p[i+2]-f)/(p[i+2]-p[i+1])),min=0) for i in range(n)]).to(C)
M=_mel()
def mel(a): return torch.log10(M@torch.stft(a,2048,512,window=W,return_complex=True).abs()+1e-3)*20
def far(a,b): return float((mel(a)-mel(b)).abs().mean()) # dB
