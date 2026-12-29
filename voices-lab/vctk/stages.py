import sys,os; sys.path[:0]=[os.path.expanduser('~/.cache/fsc-vctk'),os.path.expanduser('~/.cache/fsc-vctk/crisp')]
import torch; torch.cuda.set_per_process_memory_fraction(5*2**30/torch.cuda.get_device_properties(0).total_memory)
from steady_cl import *; from meas import *; from mix import G as GR,sex
v=F_.v; TT=[t for t in ts][:14]
def m(A): A=[a/np.sqrt((a**2).mean()+1e-12)*.06 for a in A if len(a)>30000]; H=np.concatenate([hiss(a) for a in A]); l=np.mean([ltas(a) for a in A],0); return np.array([*np.median(H,0),*l[3:],*np.mean([sharp(a) for a in A],0),np.mean([contrast(a) for a in A])])
def say(s,d):
    with torch.no_grad(): return [v.audio(v.latent([T[t]],s,q,seed=int(t))[0])[0].cpu().numpy()[:int(float(q)*44100)] for t in TT for q in[v.secs([T[t]],d)]]
def show(n,x): print('%-34s'%n,*['%6.1f'%q for q in x[:4]],'|',*['%6.1f'%q for q in x[4:8]],'|',*['%5.1f'%q for q in x[8:10]],'| %.2f'%x[10],flush=True)
print('%-34s hiss 0-1k 1-2k 2-4k 4-8k | 2-4k 4-8k 8-12k 12-16k | sharp | formants'%'')
O=torch.load('ours3.pt'); P2={s[:-3]:torch.load('people2/'+s) for s in sorted(os.listdir('people2')) if s.startswith('p')}
for n,f in(('women','F'),('men','M')):
    show(f'makers {n}',np.mean([m(say(*style(f'{f}{i}'))) for i in range(1,6)],0))
    for g in('uk','ny'):
        W=[s for s in(GR['north']+GR['south'] if g=='uk' else GR['ny']) if sex[s]==f and s in P2][:5]
        if not W: continue
        rec=[[sf.read(f'clean/{s}_{t}.wav')[0] for t in TT if os.path.exists(f'clean/{s}_{t}.wav')] for s in W]
        raw_=[[resample_poly(sf.read(f'clips/{s}_{t}.flac')[0],147,160) for t in TT if os.path.exists(f'clips/{s}_{t}.flac')] for s in W]
        show(f'{g} {n}: recordings',np.mean([m(a) for a in raw_],0)); show(f'{g} {n}: cleaned',np.mean([m(a) for a in rec],0))
        with torch.no_grad(): rt=[[v.audio(F_.data(None,cl(f'{s}_{t}')))[0].cpu().numpy() for t in TT if os.path.exists(f'clean/{s}_{t}.wav')] for s in W]
        show(f'{g} {n}: through the encoder',np.mean([m(a) for a in rt],0)); show(f'{g} {n}: their voice files',np.mean([m(say(*P2[s])) for s in W],0))
        avg_=lambda j:unit(sum(P2[s][j] for s in P2 if s in(GR['north']+GR['south'] if g=='uk' else GR['ny']) and sex[s]==f)); show(f'{g} {n}: average of them',m(say(avg_(0),avg_(1))))
for k in('gb-f','gb-m2','ny-f-more','ny-m-more'): show('final '+k,m(say(*O[k])))
for n in('F3','M2'):
    s,d=style(n); show(n,m(say(s,d))); f=f'known-{n}-0.01-0.02.pt'; show(f'{n} rebuilt from its sound',m(say(torch.load(f),d)))
