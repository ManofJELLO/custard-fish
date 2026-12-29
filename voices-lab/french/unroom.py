# what a room and a microphone do to a voice file, learnt on ready voices whose clean file is known, then taken out of the people's
exec(open(__import__('os').path.expanduser('~/.cache/fsc-aaf/hold.py')).read().split("ref=[k for k")[0])
from enc9 import spoil
ref=[k for k in C_ if k.startswith('ctell1-10')][:15]+[k for k in C_ if k.startswith('ctell2-20')][:15]; N=[]
for n in('F1','F4','F5','M1','M2','M5'):
    s,d=style(n); r=np.random.default_rng(5); a,b={},{}
    for i,k in enumerate(ref):
        with torch.no_grad(): q=vv.secs([T8[k]],d); l,_=vv.latent([T8[k]],s,q,seed=100+i); y=vv.audio(l)[0,:l.shape[2]*3072].cpu().numpy()
        a[k]=lat('enc8',low(y).copy()); b[k]=lat('enc8',low(cleaned(spoil(y,r))).copy())
    fit_r(f'room {n} clean',a,d,steps=200); fit_r(f'room {n} spoilt',b,d,steps=200); N.append(OUT[f'room {n} spoilt'][0]-OUT[f'room {n} clean'][0])
X=torch.stack(N).reshape(len(N),-1); m=X.mean(0); print('the room\'s mark is alike across voices:',[round(float(torch.cosine_similarity(x,(X.sum(0)-x),0)),2) for x in X]); ROOM=m.reshape(1,50,256); OUT['ROOM']=(ROOM,None); torch.save(OUT,f)
sc('room F5 spoilt')
for s in('ctell2-26','ctell2-30'):
    p,d=OUT[s+' 8'] if s!='ctell2-26' else OUT['ctell2-26 plain']; print(s,'has %.2f of the mark'%float(((p-START).reshape(-1)@m)/(m@m)))
    for k in(.7,1.4): OUT[f'{s} -room {k}']=(unit(p-k*ROOM),d); sc(f'{s} -room {k}',s)
    OUT[f'{s} -room .7 crisp']=(unit(p-.7*ROOM+.6*QUS),d); sc(f'{s} -room .7 crisp',s)
for g in 'FM':
    for k in(.7,1.4): a=OUT[f'alike {g} 8']; OUT[f'alike {g} -room {k}']=(unit(a[0]-k*ROOM),a[1]); sc(f'alike {g} -room {k}')
    OUT[f'alike {g} -room .7 crisp']=(unit(a[0]-.7*ROOM+.6*QUS),a[1]); sc(f'alike {g} -room .7 crisp')
torch.save(OUT,f)
