import sys,os; sys.path[:0]=[os.path.expanduser('~/.cache/fsc-vctk'),os.path.expanduser('~/.cache/fsc-vctk/crisp')]
import torch; torch.cuda.set_per_process_memory_fraction(5*2**30/torch.cuda.get_device_properties(0).total_memory)
from lean import *; from meas import *; from mix import *; from contour import T
v=LVoice(); TT=sorted(T)[:8]; O=torch.load('ours3.pt'); ms=lambda sx:(unit(sum(style(f'{sx}{i}')[0] for i in range(1,6))))
def m(A): A=[a/np.sqrt((a**2).mean()+1e-12)*.06 for a in A]; H=np.concatenate([hiss(a) for a in A]); l=np.mean([ltas(a) for a in A],0); return np.array([*np.median(H,0),*l[3:],*np.mean([sharp(a) for a in A],0),np.mean([contrast(a) for a in A])])
def say(s,d):
    with torch.no_grad(): return [v.audio(v.latent([T[t]],s,q,seed=int(t))[0])[0].cpu().numpy()[:int(float(q)*44100)] for t in TT for q in[v.secs([T[t]],d)]]
show=lambda n,x:print('%-34s'%n,*['%6.1f'%q for q in x[:4]],'|',*['%6.1f'%q for q in x[4:8]],'|',*['%5.1f'%q for q in x[8:10]],'| %.2f'%x[10],flush=True)
allp=ms('F')+ms('M'); allp=unit(allp)
for k,p,sx in(('gb-f','F5','F'),('gb-m2','M5','M'),('ny-f-more','F1','F'),('ny-m-more','M1','M')):
    s,d=O[k]; show(k,m(say(s,d)))
    for a in(.2,.4,.7): show(f'  away from the common middle {a}',m(say(unit(s+a*(s-allp)),d)))
    for a in(.15,.3,.5): show(f'  towards {p} {a}',m(say(unit((1-a)*s+a*style(p)[0]),d)))
    for a in(.15,.3,.5): show(f'  towards the makers\' average {a}',m(say(unit((1-a)*s+a*ms(sx)),d)))
