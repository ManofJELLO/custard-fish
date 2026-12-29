# every clip's melody on the time axis of F5 saying the same sentence
import json,sys,os,numpy as np,soundfile as sf,parselmouth,collections
from scipy.signal import resample_poly
from scipy.fft import dct
from multiprocessing import Pool
S=__import__('os').path.expanduser('~/.cache/fsc-vctk/steer/'); HOP=.01
m=json.load(open('meta.json')); G=json.load(open('groups.json'))
T={t:collections.Counter(v[0] for k,v in m.items() if k.endswith('_'+t)).most_common(1)[0][0].split('She is given')[0].replace(' ,',',') for t in [f'{i:03}' for i in range(1,25)]}
def mel():
    n=512; f=np.fft.rfftfreq(n,1/16000); p=np.linspace(np.log(1+100/700),np.log(1+7600/700),34); h=700*(np.exp(p)-1)
    return np.array([np.clip(np.minimum((f-h[i])/(h[i+1]-h[i]),(h[i+2]-f)/(h[i+2]-h[i+1])),0,None) for i in range(32)])
MEL=mel()
def feats(a,sr):
    a=resample_poly(a,16000,sr) if sr!=16000 else a
    e=np.sqrt(np.convolve(a*a,np.ones(320)/320,'same')); on=np.flatnonzero(e>e.max()*.02); a=a[max(0,on[0]-160):on[-1]+160]
    x=np.pad(a,256); fr=np.lib.stride_tricks.sliding_window_view(x,512)[::160]*np.hanning(512); n=len(a)//160; fr=fr[:n]
    c=dct(np.log(np.abs(np.fft.rfft(fr))**2@MEL.T+1e-6),axis=1,norm='ortho')[:,:14]; en=c[:,0].copy(); c=(c-c.mean(0))/(c.std(0)+1e-6); d=np.gradient(c,axis=0)*2
    s=parselmouth.Sound(a.astype(np.float64),16000); p=s.to_pitch_ac(time_step=HOP,pitch_floor=65,pitch_ceiling=450,voicing_threshold=.5,octave_jump_cost=.6)
    t=(np.arange(n)+.5)*HOP; f=np.array([p.get_value_at_time(x) for x in t]); return np.hstack([c,d]),12*np.log2(f/100),en
def dtw(A,B):
    D=np.sqrt(((A[:,None]-B[None])**2).sum(-1)); n,k=D.shape; C=np.full((n+1,k+1),np.inf); C[0,0]=0; P=np.zeros((n,k),np.int8)
    for i in range(n):
        for j in range(k):
            o=(C[i,j],C[i,j+1]+.0*D[i,j],C[i+1,j]); q=int(np.argmin(o)); P[i,j]=q; C[i+1,j+1]=o[q]+D[i,j]
    i,j=n-1,k-1; path=[]
    while True:
        path.append((i,j))
        if i==0 and j==0: break
        q=P[i,j]
        if (q==0 or q==1) and i>0: i-=1
        if (q==0 or q==2) and j>0: j-=1
        if P[path[-1]]==0 and (path[-1][0]==0 or path[-1][1]==0): i,j=max(path[-1][0]-1,0),max(path[-1][1]-1,0)
    return np.array(path[::-1])
REF=None
def one(k):
    s,t=k.split('_'); a,sr=sf.read(f'clips/{k}.flac'); c,f,e=feats(a,sr); R=np.load(f'ref/{t}.npz'); p=dtw(R['c'],c); n=len(R['c'])
    out=np.full(n,np.nan); cnt=np.zeros(n); en=np.zeros(n); tt=np.zeros(n)
    for i in range(n):
        j=p[p[:,0]==i,1]; cnt[i]=len(j); en[i]=e[j].mean(); tt[i]=j.mean(); v=f[j]; v=v[~np.isnan(v)]
        if len(v): out[i]=np.median(v)
    return k,out,en,tt*HOP
if __name__=='__main__':
    os.makedirs('ref',exist_ok=True); sys.path.insert(0,S); import probe; from saylib import sayl; probe.init()
    for t,x in T.items():
        a=sayl(probe.V['F5'],x); c,f,e=feats(a,44100); np.savez(f'ref/{t}.npz',c=c,f=f,e=e); sf.write(f'ref/{t}.wav',a,44100)
    with Pool(6) as p: r=p.map(one,sorted(m),chunksize=8)
    import pickle; pickle.dump((T,r),open('contours.pkl','wb')); print(len(r))
