from person import *; from gaps import *; import enc,person,soundfile as sf
def cl(k): # the clip with as much silence around it as the ready voices leave
    a,_=sf.read(f'clean/{k}.wav'); e=np.sqrt(np.convolve(a*a,np.ones(882)/882,'same')); on=np.flatnonzero(e>e.max()*.03); lo,hi=on[0],on[-1]; fade=np.minimum(1,np.minimum((np.arange(len(a))-lo+2646)/1764,(hi+4410-np.arange(len(a)))/1764)).clip(0,1)
    a=(a*fade)[max(0,lo-2646):hi+4410]; y=np.zeros(math.ceil((hi-lo+int(.96*44100))/3072)*3072); p=int(.43*44100)-min(lo,2646); y[p:p+len(a)]=a; return torch.tensor(y+np.random.default_rng(0).standard_normal(len(y))*3e-5,dtype=torch.float32)
F_=Fit(); v=F_.v
