from wmake import *; import wsay_text as W_; exec("Z=lambda s:np.zeros(int(44100*s)); B=np.sin(np.arange(4410)*2*np.pi*660/44100)*np.hanning(4410)*.05; lev=lambda a:a*(.1/np.sqrt((a[np.abs(a)>.01]**2).mean()))")
from wpace import tk
M=torch.load(HOME+'made.pt'); o=[]
for k,(g,l) in enumerate((('F','fr'),('F','en'),('M','fr'),('M','en')),1):
    o+=[x for _ in range(k) for x in(B,Z(.12))]+[Z(.3)]
    for t in W_.SAY[l]: o+=[lev(tk(*M[g+' away'],t,l,1.25,1)),Z(.35)]
    o.append(Z(.5))
y=np.concatenate(o); y*=min(1,.97/abs(y).max()); sf.write(W0+'listen/cameroon-slower.wav',y,44100,subtype='PCM_16'); print(len(y)/44100)
