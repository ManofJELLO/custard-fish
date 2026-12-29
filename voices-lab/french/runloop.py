from loop import *; import random
F0=torch.load(A_+'fits.pt'); SOLO=['ctell2-26','ctell2-30']; ALIKE={'F':['ctell1-11','ctell1-17','ctell2-24','ctell2-33'],'M':['ctell1-03','ctell2-19','ctell3-46','ctell4-58']}
for s in F0: OUT.setdefault(s+' 8',F0[s])
def avg(ns): return tuple(unit(sum(OUT[n][j] for n in ns)/len(ns)) for j in(0,1))
# 1. one person, and ways to take the noise out
for s in SOLO:
    a=OUT[s+' 8']; ks=[k for k in C_ if k.startswith(s)]; sc(s+' 8',s)
    dat,dur=recs(s,'enc9'); fit(s+' 9',dat,dur); sc(s+' 9',s)
    for h in '89': fit(f'{s} own{h}',own_speech(a,ks,h),start=a[0],d=a[1]); sc(f'{s} own{h}',s)
    b=OUT[s+' 9']; fit(f'{s} 9own9',own_speech(b,ks,'9'),start=b[0],d=b[1]); sc(f'{s} 9own9',s)
# 2. people who sound alike, against any four and all ten
for g in 'FM':
    for s in ALIKE[g]:
        for e in '89':
            if f'{s} {e}' not in OUT: dat,dur=recs(s,'enc'+e); fit(f'{s} {e}',dat,dur)
        if f'{s} 8' not in S: sc(f'{s} 8',s)
    for e in '89': OUT[f'alike {g} {e}']=avg([f'{s} {e}' for s in ALIKE[g]]); sc(f'alike {g} {e}')
    r=random.Random(1)
    for i in range(3): p=r.sample(W[g],4); OUT[f'any four {g} {i}']=avg([s+' 8' for s in p]); sc(f'any four {g} {i}'); print('     ',p)
torch.save(OUT,f)
