# the folders of PWr AZON that are one person, by voiceprint; then the people with good clips
import os,json,collections,sys,numpy as np,soundfile as sf; sys.path.insert(0,os.path.expanduser('~/.cache/fsc-vctk')); from multiprocessing import Pool
H=os.path.expanduser('~/.cache/fsc-world/poland/'); A=json.load(open(H+'clips.json')); by=collections.defaultdict(list); [by[a[1]].append(a) for a in A]
def v(s):
    from hear import who
    V=[]
    for a in by[s][::max(1,len(by[s])//10)][:10]: x,sr=sf.read(H+'raw/'+a[0]); x=x if x.ndim==1 else x.mean(1); V.append(who(x/np.sqrt((x**2).mean()+1e-9)*.06))
    m=np.mean(V,0); return s,m/np.linalg.norm(m)
if __name__=='__main__':
    S=[s for s in by if len(by[s])>=12]
    with Pool(5) as p: V=dict(p.map(v,S,chunksize=1))
    F={t['id']:t for t in json.load(open(H+'fid.json'))}; G=[]
    for s in sorted(S,key=lambda s:F[s]['room']):
        g=next((g for g in G if s[0]==g[0][0] and np.mean([V[s]@V[q] for q in g])>.7),None); (g.append(s) if g else G.append([s]))
    G.sort(key=lambda g:g[0][0]); print(len(G),'people',collections.Counter(g[0][0] for g in G)); P={}
    for i,g in enumerate(G):
        ok=[s for s in g if F[s]['khz']>=13 and F[s]['hi']>-20 and F[s]['room']<-40 and F[s]['clip']<.004]; n=sum(len(by[s]) for s in ok); b=min(ok,key=lambda s:F[s]['room'],default=None); print(g[0][0],i,'folders',len(g),'good',len(ok),'clips',n,F[b] if b else {k:F[g[0]][k] for k in('khz','hi','room','f0')})
        if ok: P[f'{g[0][0]}p{i}']=ok
    json.dump(P,open(H+'people.json','w'))
