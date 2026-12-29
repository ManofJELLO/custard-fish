# the recordings, cleaned: rumble and each speaker's own steady hiss out, breaths and clicks in the pauses silenced, long pauses shortened, everyone at one speaking speed
import sys,glob,json,subprocess,os,collections,soundfile as sf; from gaps import *; from multiprocessing import Pool
from scipy.special import exp1
os.environ['OMP_NUM_THREADS']='1'
HP2=butter(4,65,'hp',fs=44100,output='sos'); N=1764; H=441; WN=np.sqrt(np.hanning(N+1)[:N])
def load(k): a,sr=sf.read(f'clips/{k}.flac'); return sosfilt(HP2,resample_poly(a,147,160))
def spec(a): x=np.pad(a,(N,N+H)); f=np.lib.stride_tricks.sliding_window_view(x,N)[::H]*WN; return np.fft.rfft(f)
def back(X,n):
    f=np.fft.irfft(X,N)*WN; y=np.zeros(len(f)*H+N); w=np.zeros_like(y)
    for i,r in enumerate(f): y[i*H:i*H+N]+=r; w[i*H:i*H+N]+=WN**2
    return (y/np.maximum(w,1e-3))[N:N+n]
def talk(a,n): p=vad(a); return np.interp((np.arange(n)*H-N/2)/44100,np.arange(len(p))*.032+.016,p,left=0,right=0)
def hiss(ks): # the speaker's noise: what the quietest moments of all their clips have in common
    q=[]
    for k in ks: a=load(k); X=np.abs(spec(a))**2; p=talk(a,len(X)); e=X.sum(1); ok=(p<.15)&(e>1e-9); ok[:5]=ok[-5:]=False; z=X[ok]; q+=[z[np.argsort(z.sum(1))[:max(1,len(z)//2)]]] if len(z)>5 else []
    return np.median(np.concatenate(q),0)/np.log(2) if q else None
def denoise(X,noise,floor=10**(-30/20)): # Ephraim and Malah's log-spectral rule
    P=np.abs(X)**2; g=P/(noise*1.6+1e-12); G=np.ones_like(P); old=np.ones(P.shape[1])
    for i in range(len(P)):
        xi=np.maximum(.96*old+.04*np.maximum(g[i]-1,0),10**-2.5); v=np.clip(xi/(1+xi)*g[i],1e-6,500); G[i]=np.clip(xi/(1+xi)*np.exp(.5*exp1(v)),floor,1); old=G[i]**2*g[i]
    return X*G
def one(arg):
    k,noise,want=arg; a=load(k); X=spec(a); p=talk(a,len(X)); y=back(denoise(X,noise),len(a)) if noise is not None else a
    e=np.sqrt(np.convolve(y*y,np.ones(882)/882,'same')[::H]+1e-14); n=len(e); p=np.interp((np.arange(n)*H)/44100,(np.arange(len(p))*H-N/2)/44100,p); sp=np.sqrt((e[e>np.percentile(e,95)*.15]**2).mean()); db=20*np.log10(e/sp)
    on=(p>.45)&(db>-42); keep=on.copy(); idx=np.flatnonzero(on)
    if len(idx)<10: return k,None
    for i in idx: # what belongs to a word but the detector leaves out: up to 160 ms of its end or 100 ms of its start, while it hasn't gone quiet
        for d,m in((1,16),(-1,10)):
            j=i+d
            while 0<=j<n and abs(j-i)<=m and not keep[j] and db[j]>-36: keep[j]=True; j+=d
    r=np.flatnonzero(np.diff(np.r_[0,keep.astype(int),0])).reshape(-1,2); r=[list(q) for q in r]; z=[r[0]]
    for q in r[1:]: (z[-1].__setitem__(1,q[1]) if q[0]-z[-1][1]<8 else z.append(q)) # a stop consonant's own silence stays as it is
    z=[q for q in z if q[1]-q[0]>=6]; g=np.zeros(n)
    for i,j in z: g[max(0,i-2):j+3]=1
    gg=np.convolve(np.interp(np.arange(len(y))/H,np.arange(n),g),np.hanning(662)/np.hanning(662).sum(),'same'); y=y*(10**(-26/20)+(1-10**(-26/20))*gg)
    out=[y[max(0,z[0][0]*H-6000):z[0][0]*H]]; cut=0 # pauses: up to .2 s as they are, what's over that to a quarter
    for q,nx in zip(z,z[1:]+[None]):
        out.append(y[q[0]*H:q[1]*H])
        if nx: gap=y[q[1]*H:nx[0]*H]; m=len(gap); w=int(min(m,.2*44100+.25*max(0,m-.2*44100))); h=w//2; cut+=m-w; f=min(441,h); c=gap[:h].copy(); d=gap[m-(w-h):].copy(); out+=[c,d]
    body=np.concatenate(out[1:]); out.append(y[z[-1][1]*H:z[-1][1]*H+6000]); y=np.concatenate(out); secs=len(body)/44100; ratio=float(np.clip(want/secs,.7,1.25)) if want else 1
    y=y*(.06/max(1e-6,sp)); f=f'clean/{k}'; sf.write(f+'.a.wav',y,44100,subtype='FLOAT')
    if abs(ratio-1)>.03: subprocess.run(['rubberband','-q','-3','--time',f'{ratio:.4f}',f+'.a.wav',f+'.wav'],check=True,stderr=subprocess.DEVNULL); os.remove(f+'.a.wav')
    else: os.replace(f+'.a.wav',f+'.wav')
    return k,(secs,cut/44100,ratio,sf.info(f+'.wav').duration)
def body(a): e=np.sqrt(np.convolve(a*a,np.ones(882)/882,'same')); on=np.flatnonzero(e>e.max()*.03); return (on[-1]-on[0])/44100
if __name__=='__main__':
    m=json.load(open('meta.json')); by=collections.defaultdict(list); [by[k.split('_')[0]].append(k) for k in sorted(m) if os.path.exists(f'clips/{k}.flac')]; who=sys.argv[1].split(',') if len(sys.argv)>1 else sorted(by)
    W={}
    for f in glob.glob('ref/*.wav'): a,sr=sf.read(f); W[os.path.basename(f)[:-4]]=body(resample_poly(a,44100,sr) if sr!=44100 else a)
    with Pool(4) as P:
        no=dict(zip(who,P.map(hiss,[by[s] for s in who],chunksize=1))); R=dict(P.imap_unordered(one,[(k,no[s],W.get(k.split('_')[1])) for s in who for k in by[s]],chunksize=8))
    json.dump(R,open('clean.json','w')); S=collections.defaultdict(list); [S[k.split('_')[0]].append(v) for k,v in R.items() if v]
    for s in who: v=np.array(S[s]); print(s,'clips',len(v),'pauses cut %.2f s, stretched to %.2f of their length (%.2f to %.2f)'%(v[:,1].mean(),v[:,2].mean(),v[:,2].min(),v[:,2].max()),flush=True)
