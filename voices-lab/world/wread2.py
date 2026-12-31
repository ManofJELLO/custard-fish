# how often "read" isn't heard as "read", over 40 takes: clips for the app's own whisper (phone_clips_heard)
from wmake import *; O4=torch.load('ours4.pt'); L=W0+'listen/read40/'; os.makedirs(L,exist_ok=True); g=lambda f:torch.load(HOME+f,weights_only=False)
V_={'M5':style('M5'),'british':O4['gb-m2'],'nymaN':O4['ny-m-more'],'nigerian':torch.load(W0+'nigeria/made.pt')['M away'],'strict':g('steady-b.pt')['M'],'steady':g('steady.pt')['M'],'first':g('made.pt')['M away']}
d=V_['strict'][1]
FT=torch.load(HOME+'fits10.pt'); ns=[n for n in FT if n[0]=='M']; mean=sum(FT[n][0] for n in ns)/len(ns); dv=torch.stack([FT[n][0]-mean for n in ns]).reshape(len(ns),50,256); mk=lambda c:unit(unit(mean+torch.tensordot(torch.tensor(c[:len(ns)],dtype=torch.float32),dv,1)[None])+float(c[-1])*QUS)
top=torch.load(HOME+'search-M-b.pt',weights_only=False)[3]
for i,r in enumerate(sorted(top,key=lambda r:r['cost'])[1:7]): V_[f'cand{i}']=(mk(r['c']),d); print(i,'near %.2f waver %.2f esses %.0f'%(r['near'],r['wav'],r['ess']))
torch.save({k:v for k,v in V_.items() if k[:4]=='cand'},HOME+'cands-M.pt')
for n,x in V_.items():
    for q,t in enumerate(["May I read a file?","I can read the page to you."]):
        for sd in range(1,41 if q==0 else 21):
            a=talk_(*x,[t],seed=sd)[0]; a=np.concatenate([np.zeros(8000),resample_poly(a/np.abs(a).max()*.6,160,441),np.zeros(16000)]); (a*32767).astype('<i2').tofile(L+f'{n}-{q}-{sd:02d}.pcm')
