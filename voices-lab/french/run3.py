import sys,subprocess,json,os; from lab import *
OUT=torch.load(A_+'loop.pt'); R=OUT['ROOM'][0]; O=torch.load(os.path.expanduser('~/.cache/fsc-vctk/ours4.pt')); print(type(O),list(O)[:6] if hasattr(O,'keys') else len(O)); print({s:g for g in 'FM' for s in W[g] if s in('ctell2-26','ctell2-30')},flush=True)
for n,v in O.items():
    try: p,d=v[0].reshape(1,50,256),v[1].reshape(1,8,16)
    except Exception as e: print(n,repr(e)); continue
    for k in(0,.5,1.): q=p.cpu()-k*R; q=q/q.norm(dim=-1,keepdim=True); score(f'app {n} -room {k}',[say(q,d.cpu(),t) for t in same],None)
