from person import *; from gaps import *; import enc,person,soundfile as sf
def cl(k): # the clip with as much silence around it as the ready voices leave
    a,_=sf.read(f'clean/{k}.wav'); e=np.sqrt(np.convolve(a*a,np.ones(882)/882,'same')); on=np.flatnonzero(e>e.max()*.03); lo,hi=on[0],on[-1]; fade=np.minimum(1,np.minimum((np.arange(len(a))-lo+2646)/1764,(hi+4410-np.arange(len(a)))/1764)).clip(0,1)
    a=(a*fade)[max(0,lo-2646):hi+4410]; y=np.zeros(math.ceil((hi-lo+int(.96*44100))/3072)*3072); p=int(.43*44100)-min(lo,2646); y[p:p+len(a)]=a; return torch.tensor(y+np.random.default_rng(0).standard_normal(len(y))*3e-5,dtype=torch.float32)
F_=Fit(); v=F_.v
def lev(s,d):
    G=[]
    with torch.no_grad():
        for t in TX:
            for sd in(1,2): q=v.secs([t],d); G+=gaps(v.audio(v.latent([t],s,q,seed=sd)[0])[0].cpu().numpy()[:int(float(q)*44100)])
    G=np.array(G).reshape(-1,3); return 'pauses %d level %.0f loudest %.0f'%(len(G),np.median(G[:,1]),np.median(G[:,2]))
if __name__=='__main__':
    with torch.no_grad():
        r=float(sum(v.secs([T[t]],style('F5')[1]) for t in ts)); print('length against F5:',{p:round(float(sum(v.secs([T[t]],style(p)[1]) for t in ts))/r,2) for p in P},{n:round(float(sum(v.secs([T[t]],q[1]) for t in ts))/r,2) for n,q in torch.load('list4.pt').items()},flush=True)
    print('start (average of the ten):',lev(START,START_D))
    for s in('p360','p267','p306'):
        dat={t:F_.data(None,cl(f'{s}_{t}')) for t in ts if os.path.exists(f'clean/{s}_{t}.wav')}
        with torch.no_grad(): G=[]; [G.extend(gaps(v.audio(dat[t])[0].cpu().numpy())) for t in dat]; G=np.array(G).reshape(-1,3)
        print(s,'recordings through the encoder and back: level %.0f loudest %.0f'%(np.median(G[:,1]),np.median(G[:,2])))
        p=F_.fit(dat,steps=300,lr=.01,pull=.03,say=s); old=torch.load(f'people/{s}.pt'); print('   before',lev(*old),'| cleaned',lev(p,old[1]),flush=True)
