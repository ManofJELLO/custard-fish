from wmake import *; import wsay_text; Q=torch.load(W0+'fidelity.pt'); O4=torch.load('ours4.pt'); Z=lambda s:np.zeros(int(44100*s)); B=np.sin(np.arange(4410)*2*np.pi*660/44100)*np.hanning(4410)*.05; lev=lambda a:a*(.1/np.sqrt((a[np.abs(a)>.01]**2).mean())); o=[]
for k,x in enumerate((O4['gb-f'],(Q['women whole'][0],O4['gb-f'][1]),(Q['women cut'][0],O4['gb-f'][1])),1):
    o+=[x_ for _ in range(k) for x_ in(B,Z(.12))]+[Z(.3)]
    for a in talk_(*x,EN): o+=[lev(a),Z(.35)]
y=np.concatenate(o); y*=min(1,.97/abs(y).max()); sf.write(W0+'listen/same-women-whole-and-cut.wav',y,44100,subtype='PCM_16'); print(len(y)/44100)
