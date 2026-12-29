import sys,pickle,json,numpy as np,torch,time,soundfile as sf,warnings; warnings.simplefilter('ignore')
from net import *; from contour import MEL,T,G,m
from scipy.signal import resample_poly
torch.set_num_threads(int(sys.argv[4]) if len(sys.argv)>4 else 4)
which,base,alpha=sys.argv[1],sys.argv[2],float(sys.argv[3]); q=pickle.load(open('vowels.pkl','rb')); G={k:v.split() for k,v in G.items()}; ts=sorted(T); TEST=['002','006','010','013','015','017','020']
sth=['p308','p301','p310','p345']; us=[s for s in G['us'] if s not in sth]; rng=np.random.default_rng(3); h=rng.permutation(us)
W=lambda ss:[s for s in ss if next(v[3] for k,v in m.items() if k.startswith(s))=='F']
usw=W(us); hw=rng.permutation(usw)
A,B={'northw':(W(G['north']),usw),'nyw':(W(G['ny']),usw),'randomw':(list(hw[::2]),list(hw[1::2])),'southw':(W(G['south']),usw),'north':(G['north'],us),'ny':(G['ny'],[s for s in us if s!='p305']),'random':(list(h[::2]),list(h[1::2])),'known':(W(G['north']),usw),'south-us':(sth,us),'england':(G['north']+G['south'],us)}[which]
n_=1411; win=torch.hann_window(n_); f=torch.fft.rfftfreq(n_,1/44100).numpy(); p=np.linspace(np.log(1+100/700),np.log(1+7600/700),34); hz=700*(np.exp(p)-1)
M=torch.tensor(np.array([np.clip(np.minimum((f-hz[i])/(hz[i+1]-hz[i]),(hz[i+2]-f)/(hz[i+2]-hz[i+1])),0,None) for i in range(32)]),dtype=torch.float32)
DCT=torch.tensor(np.array([[np.cos(np.pi*k*(2*i+1)/64)*np.sqrt(2/32) for i in range(32)] for k in range(1,13)]),dtype=torch.float32)
def cep(a,o,n):   # n frames of 10 ms from o seconds
    a=F.pad(a[int(o*44100):],(n_//2,n_)); fr=a.unfold(0,n_,441)[:n]; return torch.log((torch.fft.rfft(fr*win).abs()**2)@M.T+1e-5)@DCT.T
def lead(t):
    a,_=sf.read(f'ref/{t}.wav'); a=resample_poly(a,16000,44100); e=np.sqrt(np.convolve(a*a,np.ones(320)/320,'same')); return max(0,np.flatnonzero(e>e.max()*.02)[0]-160)/16000
def sm(x): return np.apply_along_axis(lambda c:np.convolve(c,np.ones(5)/5,'same'),0,x)
def grp(ss,t): return np.array([sm(q[f'{s}_{t}'][:,:12]) for s in ss if f'{s}_{t}' in q])
v=Voice(); s0,dp=style(base); D={}
with torch.no_grad():
    for t in ts:
        a,b=grp(A,t),grp(B,t); d=a.mean(0)-b.mean(0); se=np.sqrt(a.var(0,ddof=1)/len(a)+b.var(0,ddof=1)/len(b)); tt=(d/se)**2; w=np.clip(1-1/tt,0,1)
        secs=v.secs(T[t],dp); y=v.audio(v.latent(T[t],s0,secs),secs); n=len(d); o=lead(t); c=cep(y,o,n); n=min(n,len(c)); e=np.load(f'ref/{t}.npz')['e'][:n]; on=torch.tensor(e>e.max()-18)
        sd=c[on].std(0); D[t]=dict(secs=secs,o=o,n=n,c=c[:n],on=on,sd=sd,raw=torch.tensor(d[:n],dtype=torch.float32),d=torch.tensor((d*w)[:n],dtype=torch.float32),b=torch.tensor(b.mean(0)[:n],dtype=torch.float32))
def norm(c,k): c=c[k['on']]; return (c-c.mean(0))/k['sd']
def change(s,t,**kw):
    k=D[t]; y=v.audio(v.latent(T[t],s,k['secs'],**kw),k['secs']); return norm(cep(y,k['o'],k['n']),k)-norm(k['c'],k),y
def judge(s,which_ts):
    a,b=[],[]
    with torch.no_grad():
        for t in which_ts: a.append(change(s,t)[0]); g=D[t]['raw'][D[t]['on']]; b.append(g-g.mean(0))
    a,b=torch.cat(a).reshape(-1),torch.cat(b).reshape(-1); return float((a@b)/(b@b)),float(torch.corrcoef(torch.stack([a,b]))[0,1])
if which=='known':
    o3=style('F3')[0]; hid=s0+.4*(o3-s0); hid=hid/hid.norm(dim=-1,keepdim=True); print('hidden voice is %.3f away'%float((hid-s0).norm(dim=-1).mean()))
    with torch.no_grad():
        for t in ts:
            k=D[t]; y=v.audio(v.latent(T[t],hid,k['secs']),k['secs']); z=torch.zeros_like(k['c']); z[k['on']]=norm(cep(y,k['o'],k['n']),k)-norm(k['c'],k); k['d']=k['raw']=z
TR=[t for t in ts if t not in TEST]; s=s0.clone().requires_grad_(); opt=torch.optim.Adam([s],lr=.002); T0=time.time()
for ep in range(10):
    for t in rng.permutation(TR):
        c,_=change(s,t,ck=True); g=D[t]['d'][D[t]['on']]*alpha; g=g-g.mean(0); loss=((c-g)**2).mean()/(g**2).mean()+30*((s-s0)**2).sum(-1).mean(); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): s.copy_(s/s.norm(dim=-1,keepdim=True))
    if True: print(which,base,alpha,'round',ep,'seen %.2f r=%.2f'%judge(s,TR),'| unseen %.2f r=%.2f'%judge(s,TEST),'| moved %.3f'%float((s-s0).norm(dim=-1).mean()),round(time.time()-T0),'s',flush=True)
torch.save(s.detach(),f'fit-{which}-{base}-{alpha}.pt')
