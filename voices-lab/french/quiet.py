from loop import *; from pauses import streak; from enc10 import hush,silence
E['enc10']=Enc().to(C); E['enc10'].load_state_dict(torch.load(A_+'enc10.pt')); E['enc10'].eval(); LIB=silence(); rr=np.random.default_rng(0); print(len(LIB),'silences')
ROOM=OUT['ROOM'][0]
def recs_h(s,e,h): ks=[k for k in C_ if k.startswith(s)]; y={k:cl(k) for k in ks}; return {k:hush(lat(e,a),a,LIB,rr) if h else lat(e,a) for k,a in y.items()},{k:len(a)/44100 for k,a in y.items()}
def sc2(n,near=None): A=[say(*OUT[n],t) for t in same]; S[n]=score(n,A,near); st=streak(A); S[n]['streak']=st; print('      streaks %.0f dB in %.0f%% of the pauses'%(st[0],100*st[1]),flush=True)
if __name__=='__main__':
    for s in('ctell2-30','ctell2-26'):
        for e,h in(('enc8',True),('enc10',False),('enc10',True)):
            dat,dur=recs_h(s,e,h); 
            with torch.no_grad(): x=streak([vv.audio(z)[0].cpu().numpy() for z in list(dat.values())[:10]])
            print(s,e,'hushed' if h else '','| recordings through it: streaks %.0f dB in %.0f%%'%(x[0],100*x[1]),flush=True); n=f'{s} {e[3:]}{"h" if h else "p"}'; fit(n,dat,d=OUT[s+' 8'][1]); sc2(n,s)
