from shape4_head import *
for p in PR: s,d=style(p); print(p,show(judge4('',s,d,preset[PR.index(p)])),flush=True)
for n in('gb-f','gb-m2','ny-f-more','ny-m-more'):
    s,d=O[n]; w0=who(np.concatenate(say(s,d)))
    for k in(0,.3,.6,1.,1.5): x=unit(s+k*QUS); r=judge4(n,x,d,w0); print(n,k,'unsteady',unsteady(x,d,shorts(*b)) if (b:=O['avg-'+n]) else 0,show(r),round(time.time()-T0),'s',flush=True)
