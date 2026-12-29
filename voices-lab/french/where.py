from lab import *; from enc import Enc; from enc8 import cl; import pickle
e=Enc().to(C); e.load_state_dict(torch.load(A_+'enc8.pt')); R=torch.load(A_+'fits.pt'); V=torch.load(A_+'cameroon2.pt'); O={}
g=lambda s:[k for k in C_ if k.startswith(s)][:12]
def through(k):
    with torch.no_grad(): return v.audio(e(cl(k)[None].to(C)))[0].cpu().numpy()
for s in(W['F'][0],W['F'][3],W['M'][1],W['M'][8]):
    O['recording '+s]=score('recording '+s,[raw_(k) for k in g(s)]); O['cleaned '+s]=score('cleaned '+s,[sf.read(A_+f'clean/{k}.wav')[0] for k in g(s)]); O['through '+s]=score('through the encoder '+s,[through(k) for k in g(s)])
for p in('F5','F1','M5','M1'): O[p]=score(p,[say(*style(p),t) for t in same])
for p in('F5','M5'): O['rebuilt '+p]=score('rebuilt '+p,[say(*R['own-'+p],t) for t in same])
for n in V:
    if n[2:] in('0','1.0'): O['average '+n]=score('average '+n,[say(*V[n],t) for t in same])
for x in 'FM':
    for s in W[x]: O[s]=score('one person '+s,[say(*R[s],t) for t in same],s)
pickle.dump(O,open(A_+'where.pkl','wb'))
