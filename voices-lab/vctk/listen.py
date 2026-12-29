import numpy as np,soundfile as sf
P=[2,0,7,15]; B=(np.sin(np.arange(4410)*2*np.pi*660/44100)*np.hanning(4410)*.05); Z=lambda s:np.zeros(int(44100*s))
def g(d,v,i): a=sf.read(f'{d}/en-{v}-{i}.wav')[0]; return a*(.1/np.sqrt((a[np.abs(a)>.01]**2).mean()))
for n,(v,r) in enumerate((('BritishWoman','F5'),('BritishMan','M5'),('NewYorkWoman','F5'),('NewYorkMan','M5')),1):
    o=[]
    for k,(d,w) in enumerate((('quick',v),('new0.6',v),('new1.0',v),('quick',r)),1):
        o+=[x for _ in range(k) for x in(B,Z(.12))]+[Z(.3)]
        for i in P: o+=[g(d,w,i),Z(.35)]
        o.append(Z(.6))
    y=np.concatenate(o); assert abs(y).max()<1,abs(y).max(); sf.write(f'listen/{n}-{v}.wav',y,44100,subtype='PCM_16'); print(v,round(len(y)/44100),'s',round(float(abs(y).max()),2))
