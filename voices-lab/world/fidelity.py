# the same British women, their recordings whole (48 kHz) and cut to 16 kHz as the world's were: is it the fidelity?
from wmake import *; import person; from person import *; from wbits import low; import t_clean
def esses(A): # s sounds: 8-14 kHz against 4-8; and the haze in vowels: 3-7.5 kHz between the harmonics, dB
    from meas import hiss
    r=[]
    for a in A:
        a=np.asarray(a,dtype=np.float64); f,_,X=stft(a,44100,nperseg=1024,noverlap=768); P=np.abs(X)**2; b=lambda lo,hi:P[(f>=lo)&(f<hi)].sum(0); s=(b(4000,8000)>3*b(80,2000))&(b(4000,8000)>np.percentile(b(80,8000),95)*.01); r+=list(10*np.log10(b(8000,14000)[s]/b(4000,8000)[s]+1e-9))
    return float(np.median(r)) if r else -99
if __name__=='__main__':
    ts=[t for t in sorted(person.T) if len(t)==3 and t.isdigit()]; F_=Fit(); full=F_.e; import copy; e10=copy.deepcopy(full); e10.load_state_dict(torch.load(A_+'enc10.pt')); wo=[x for x in ('p225 p228 p229 p231 p236 p244 p267 p269'.split()) if os.path.exists(f'people2/{x}.pt')][:5]; f=W0+'fidelity.pt'; Q=torch.load(f) if os.path.exists(f) else {}; print(wo,flush=True)
    for s in wo:
        Q[s+' whole']=torch.load(f'people2/{s}.pt')
        if s+' cut' in Q: continue
        dat={}
        for t in ts:
            if not os.path.exists(f'clean/{s}_{t}.wav'): continue
            a=t_clean.cl(f'{s}_{t}').cpu().numpy()
            with torch.no_grad(): dat[t]=e10(torch.tensor(low(a).copy())[None].to(C))
        person.TR=[t for t in dat if t not in person.TEST]; Q[s+' cut']=(F_.fit(dat,steps=300,lr=.01,pull=.03,say=s),Q[s+' whole'][1]); torch.save(Q,f)
    S=torch.load(W0+'six.pt'); O4=torch.load('ours4.pt')
    for k in('whole','cut'): b=[unit(sum(Q[f'{s} {k}'][j] for s in wo)/len(wo)) for j in(0,1)]; Q['women '+k]=(unit(b[0]+.6*QUS),b[1])
    torch.save(Q,f)
    for n,(s,d) in {'F5':style('F5'),'app British woman':O4['gb-f'],'women whole':Q['women whole'],'women cut':Q['women cut'],'Cameroon':S['cameroon F'][0],'Korea':S['korea F'][0],'Egypt':S['egypt F'][0]}.items():
        A=talk_(s,d,EN)+talk_(s,d,EN,seed=2); print('%-20s esses, 8-14 against 4-8 kHz: %.0f dB | pauses scratchy %.0f%%'%(n,esses(A),streak(A)[1]),flush=True)
