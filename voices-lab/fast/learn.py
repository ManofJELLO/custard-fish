# a solver of our own: when to look, and how much of each look goes into the next. Plan: G a pass with guidance (2 runs), c one without
from core import *; import time,random
S=Say(); D=torch.load('fast/data.pt',weights_only=False)
class Solver(torch.nn.Module):
    def __init__(s,plan,sp=-.4):
        super().__init__(); s.plan=plan; n=len(plan); u=np.linspace(0,1,n+1); g=u+sp*(np.cos(np.pi/2*u)-1+u); h=np.diff(g)
        s.h=torch.nn.Parameter(torch.tensor(np.log(h),dtype=torch.float32)); s.a=torch.nn.Parameter(torch.zeros(n)); s.b=torch.nn.Parameter(torch.zeros(n,n)); s.g=torch.nn.Parameter(torch.zeros(n,n))
    def table(s):
        n=len(s.plan); h=torch.softmax(s.h,0); t=torch.cat([torch.zeros(1),h.cumsum(0)[:-1]]); B=[];G=[]
        for i in range(n): # what's added after look i, from looks 0..i
            w=[4. if s.plan[j]=='G' else 1. for j in range(n)]
            B.append([ (h[j]*w[j] if j<=i else 0*h[0])+(s.b[i,j] if j<=i else 0) for j in range(n)]); G.append([(-h[j]*3+s.g[i,j]) if j<=i and s.plan[j]=='G' else 0*h[0] for j in range(n)])
        return t,1+s.a,B,G
    def run(s,q,tab=None,ck=False):
        t,a,B,G=tab or s.table(); x=q['z']; cs=[];us=[]
        for i in range(len(s.plan)):
            f=lambda x,t:S.cu(q,x,t)
            c,u=torch.utils.checkpoint.checkpoint(f,x,t[i].to(C),use_reentrant=False) if ck else f(x,t[i].to(C)); cs.append(c);us.append(u)
            x=a[i].to(C)*q['z']+sum(B[i][j].to(C)*cs[j] for j in range(i+1))+sum(G[i][j].to(C)*us[j] for j in range(i+1) if s.plan[j]=='G')
        return x
def score(m,items):
    with torch.no_grad():
        tab=m.table(); a=[];b=[]
        for q in items: x=m.run(q,tab); a.append(float(((x-q['ref'])**2).mean().sqrt()/(q['ref']**2).mean().sqrt())); b.append(far(S.sound(x),S.sound(q['ref'])))
    return np.mean(a),np.mean(b),np.max(b)
def learn(plan,its=400,lr=.01,sp=-.4,start=None):
    import torch.utils.checkpoint; m=Solver(plan,sp)
    if start: m.load_state_dict(start)
    o=torch.optim.Adam(m.parameters(),lr,betas=(.9,.98)); r=random.Random(0); t0=time.time(); cost=sum(2 if p=='G' else 1 for p in plan); z=score(m,D['te']); print(f'{plan} cost {cost}: start {z[0]:.3f} {z[1]:.2f} dB',flush=True)
    order=[]; run=[]
    for it in range(its):
        for g in o.param_groups: g['lr']=lr*min(1,(it+1)/20)*(.5+.5*math.cos(math.pi*it/its))
        if not order: order=list(D['tr']); r.shuffle(order)
        q=order.pop(); x=m.run(q,ck=False); l=((x-q['ref'])**2).mean().sqrt()/(q['ref']**2).mean().sqrt(); o.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); o.step(); run.append(float(l))
        if (it+1)%100==0: print(f'   {it+1}: {np.mean(run[-68:]):.3f} {time.time()-t0:.0f} s',flush=True)
    z=score(m,D['te']); print(f'{plan} cost {cost}: LEARNT latent {z[0]:.3f} sound {z[1]:.2f} dB worst {z[2]:.2f}',flush=True); torch.save(m.state_dict(),f'fast/solver-{plan}.pt'); return m
if __name__=='__main__':
    for p in sys.argv[1:]: learn(p)
