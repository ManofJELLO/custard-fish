# before and after, one gain for a whole voice so that its own changes of volume are heard; and clips for wear3.py
from wlevel2 import *; S=torch.load(HOME+'steady.pt',weights_only=False); Z=lambda s:np.zeros(int(44100*s)); B=np.sin(np.arange(4410)*2*np.pi*660/44100)*np.hanning(4410)*.05; o=[]
tx=[(t,LANG_) for t in W_.SAY[LANG_]]+[(t,'en') for t in EN[1:3]]
for k,x in enumerate((O4['gb-f'],M['F away'],S['F'],M['M away'],S['M']),1):
    A=[a for t,l in tx for a in talk_(*x,[t],l)]; q=np.concatenate(A); gain=.1/np.sqrt((q[np.abs(q)>.01]**2).mean()); o+=[x_ for _ in range(k) for x_ in(B,Z(.12))]+[Z(.3)]+[y for a in A for y in(a*gain,Z(.35))]+[Z(.5)]
y=np.concatenate(o); y*=min(1,.97/abs(y).max()); sf.write(W0+f'listen/{C_NAME}-steady.wav',y,44100,subtype='PCM_16'); print('sample',round(len(y)/44100),'s')
L=W0+'listen/check3/'; T_={}
for g in 'FM':
    for l,tt in {'en':EN+W_.EX['en'],LANG_:W_.SAY[LANG_]+native()}.items():
        for i,(t,a) in enumerate(zip(tt,talk_(*S[g],tt,l))): k=f'steady{g}_{l}_{l}_{i}'; sf.write(L+k+'.wav',resample_poly(a,160,441)*3,16000); T_[k]=t
json.dump(T_,open(L+'t.json','w'))
