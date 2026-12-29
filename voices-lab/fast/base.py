from core import *; import time,random
S=Say(); T=json.load(open('fast/texts.json')); VO=['F1','F2','F3','F4','F5','M1','M2','M3','M4','M5']; r=random.Random(0)
tr=[(l,x,r.choice(VO)) for l in sorted(T) for x in T[l][:2]]+[('en',x,v) for x,v in zip(T['en'][2:8],['F5','M5','BritishWoman','BritishMan','NewYorkWoman','NewYorkMan'])]
te=[(l,x,r.choice(VO)) for l in sorted(T) for x in T[l][8:9]]+[('en',T['en'][8+i%4],v) for i,v in enumerate(['F5','M5','BritishWoman','BritishMan','NewYorkWoman','NewYorkMan'])]
t=time.time(); D={}
for k,z in(('tr',tr),('te',te)):
    D[k]=[]
    for i,(l,x,v) in enumerate(z): q=S.item(l,x,v,seed=i+(1000 if k=='te' else 0)); q['ref']=S.ref(q); D[k].append(q)
torch.save(D,'fast/data.pt'); print(len(tr),len(te),'items',round(time.time()-t),'s',round(sum(q['secs'] for q in D['tr']+D['te'])),'s of speech',flush=True)
def grid(n,s): u=np.linspace(0,1,n+1); return u+s*(np.cos(np.pi/2*u)-1+u)
def solve(q,ts,ab,free=()):
    old=None; x=q['z']
    with torch.no_grad():
        for i in range(len(ts)-1):
            h=ts[i+1]-ts[i]; c,u=S.cu(q,x,ts[i]); v=c if i in free else 4*c-3*u; d=v if not ab or old is None else v+ab*(h/(2*hp))*(v-old); x=x+h*d; old,hp=v,h
    return x
def row(name,f):
    a=[];b=[]
    for q in D['te']: x=f(q); a.append(float(((x-q['ref'])**2).mean().sqrt()/(q['ref']**2).mean().sqrt())); b.append(far(S.sound(x),S.sound(q['ref'])))
    print(f'{name:34} latent {np.mean(a):.3f}  sound {np.mean(b):.2f} dB, worst {np.max(b):.2f}',flush=True)
for n in(16,8,6,5,4,3): row(f'{n} even',lambda q:solve(q,grid(n,0),0))
for n in(8,6,5,4,3):
    for s in(-.4,-.8):
        for ab in(0,.5,1): row(f'{n} spaced {s} ab {ab}',lambda q:solve(q,grid(n,s),ab))
for free in((0,),(7,),(6,7),(5,6,7),(0,1)): row(f'8 even, no guidance in {free}',lambda q:solve(q,grid(8,0),0,free))
