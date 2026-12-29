# speech by the unchanged model, on its way from noise: what the quick one is to learn
from core import *; import time,random,re,glob
from batch import cu,S; import torch.nn.functional as F
R=__import__('os').path.expanduser('~/fsc-supertonic/'); VO=['F1','F2','F3','F4','F5','M1','M2','M3','M4','M5']; N=32; KEEP=4
def grid(n,s=-.4): u=np.linspace(0,1,n+1); return u+s*(np.cos(np.pi/2*u)-1+u)
def texts():
    T={}
    for f in sorted(glob.glob(R+'crates/fsc-core/ui/*.toml')):
        c=f[-7:-5]
        if c=='zh': continue
        s=open(f).read(); ok=lambda x:len(x)>=8 and not re.search(r'[{}\\`<>|]|https?:|/',x); T[c]=[x for x in re.findall(r'= "((?:[^"\\]|\\.)*)"',s) if ok(x)]
        if c=='de': T['en']=[x for x in re.findall(r'^"((?:[^"\\]|\\.)*)" =',s,re.M) if ok(x)]
    d=open(R+'README.md').read()+open(R+'docs/DEVELOPING.md').read(); d=re.sub(r'```.*?```','',d,flags=re.S); d=re.sub(r'\[([^\]]*)\]\([^)]*\)',r'\1',d); d=re.sub(r'\s+',' ',d.replace('**',''))
    T['en']+=[x for x in re.split(r'(?<=[.!?]) ',d) if 20<=len(x)<=220 and not re.search(r'[{}\\`<>|#=_/]',x)]
    held={x for v in json.load(open('fast/texts.json')).values() for x in v[8:]}; return {k:[x for x in v if x not in held] for k,v in T.items()}
def batches(n,B,r):
    T=texts(); print({k:len(v) for k,v in T.items()},flush=True); L=sorted(T); it=[]
    for _ in range(n):
        l=r.choice(L+['en']*12); goal=r.choice([20,40,70,110,170,240])*(1 if l not in('ja','ko') else .45); x=r.choice(T[l])
        while len(x)<goal: x+=(' ' if x[-1] in '.?!।' else '. ')+r.choice(T[l])
        if r.random()<.75: v=r.choice(VO) if l!='en' or r.random()<.6 else r.choice(sorted(OWN)+['F5','M5']); st=voice(v)
        else: w=[r.random()**3 for _ in VO]; mix=lambda k:(lambda s:s/s.norm(dim=-1,keepdim=True))(sum(a*voice(q)[k] for a,q in zip(w,VO))); st=(mix(0),mix(1)); v='mix'
        it.append((l,x[:300],v,st))
    return it
def prep(l,x,st):
    i=[S.idx[ord(c)] for c in f'<{l}>'+unicodedata.normalize('NFKD',x)+f'</{l}>' if ord(c)<len(S.idx)]; i=torch.tensor([[q for q in i if q>=0]]).to(C); m=torch.ones(1,1,i.shape[1],device=C); ttl,dp=[q.to(C) for q in st]
    return S.t(text_ids=i,style_ttl=ttl,text_mask=m),m,ttl,float(S.d(text_ids=i,style_dp=dp,text_mask=m).reshape(-1)[0])/1.05
def teach(q,ts=grid(N)):
    x=q['z']; k=[x]
    for i in range(N):
        c,u=cu(q,x,float(ts[i])); x=x+float(ts[i+1]-ts[i])*(4*c-3*u)
        if (i+1)%KEEP==0: k.append(x)
    return torch.stack(k,1)
def pack(I,L,seed):
    n=max(q[1].shape[2] for q in I); p=lambda t:F.pad(t,(0,n-t.shape[2])); B=len(I)
    return dict(emb=torch.cat([p(q[0]) for q in I]),m=torch.cat([p(q[1]) for q in I]),ttl=torch.cat([q[2] for q in I]),lm=torch.ones(B,1,L,device=C),z=torch.randn(B,144,L,generator=torch.Generator().manual_seed(seed)).to(C))
if __name__=='__main__':
    n,out,seed=int(sys.argv[1]),sys.argv[2],int(sys.argv[3]); r=random.Random(seed); B=8; t0=time.time(); done=[]
    with torch.no_grad():
        I=[prep(l,x,st) for l,x,v,st in batches(n,B,r)]; o=sorted(range(n),key=lambda i:I[i][3]); G=[o[i:i+B] for i in range(0,n-B+1,B)]; r.shuffle(G)
        k=[I[i] for i in G[0]]; q=pack(k,60,1); a=cu(q,q['z'],.3)[0][:1]; w=pack(k[:1],60,1); w['z']=q['z'][:1]; b=cu(w,w['z'],.3)[0]; print('padding the text changes it by',float((a-b).abs().max()),'of',float(b.abs().max()),'| texts ready',round(time.time()-t0),'s',flush=True)
        for g,ids in enumerate(G):
            k=[I[i] for i in ids]; L=max(4,min(300,math.ceil(np.mean([q[3] for q in k])*r.uniform(.78,1.25)*44100/3072))); q=pack(k,L,seed*100000+g); X=teach(q); del k
            done.append(dict(emb=q['emb'].half().cpu(),m=q['m'].bool().cpu(),ttl=q['ttl'].half().cpu(),X=X.half().cpu())); tidy()
            if g%40==39 or g==len(G)-1: torch.save(done,out); print(g+1,'of',len(G),round(time.time()-t0),'s',flush=True)
