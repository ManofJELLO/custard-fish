# the same sound from fewer passes? distance to the 64-pass answer from the same noise, for several step rules
import sys,math,unicodedata; sys.path.insert(0,__import__('os').path.expanduser('~/.cache/fsc-vctk/steer')); import probe,numpy as np
try: probe.init(threads=3)
except TypeError: probe.init()
SS=probe.SS; TXT=["The strongest economy is still the U S by some way.","I found two files that look like what you want, but only one of them is new.","It should be dry today, with some sun in the afternoon."]
def prep(st,text):
    t=f'<en>{unicodedata.normalize("NFKD",text)}</en>'; ids=np.array([[probe.IDX[ord(c)] for c in t]],np.int64); m=np.ones((1,1,ids.shape[1]),np.float32); ttl,dp=st
    dur=float(np.ravel(SS['duration_predictor'].run(None,{'text_ids':ids,'style_dp':dp,'text_mask':m})[0])[0])/1.05; emb=SS['text_encoder'].run(None,{'text_ids':ids,'style_ttl':ttl,'text_mask':m})[0]; L=math.ceil(dur*44100/3072); x=np.random.default_rng(1).standard_normal((1,144,L)).astype(np.float32); lm=np.ones((1,1,L),np.float32)
    def f(x,t,big=8.): # velocity at time t
        y=SS['vector_estimator'].run(None,{'noisy_latent':x,'text_emb':emb,'style_ttl':ttl,'text_mask':m,'latent_mask':lm,'current_step':np.array([t*big],np.float32),'total_step':np.array([big],np.float32)})[0]; return (y-x)*big
    return f,x,dur
def grid(n,s): u=np.linspace(0,1,n+1); return u+s*(np.cos(np.pi/2*u)-1+u) # s<0: more of the steps early
def solve(f,x,ts,ab):
    old=None
    for i in range(len(ts)-1):
        h=ts[i+1]-ts[i]; v=f(x,ts[i]); d=v if not ab or old is None else v+ab*(h/(2*hp))*(v-old); x=(x+h*d).astype(np.float32); old,hp=v,h
    return x
if __name__=='__main__':
    R={}
    for p in('F5','M5'):
        for t in TXT:
            f,x,dur=prep(probe.V[p],t); a=f(x,.25,8.); b=f(x,.25,64.)
            if not R: print('is the step size really free? off by',float(np.abs(a-b).mean()/np.abs(a).mean()),flush=True)
            ref=solve(f,x,grid(64,0),0)
            for n in(3,4,5,6,8):
                for s in(0,-.4,-.8,.4):
                    for ab in(0,1,.5): R.setdefault((n,s,ab),[]).append(float(np.sqrt(((solve(f,x,grid(n,s),ab)-ref)**2).mean()/(ref**2).mean())))
    print('today: 8 even steps %.3f, 5 even steps %.3f'%(np.mean(R[8,0,0]),np.mean(R[5,0,0])))
    for n in(3,4,5,6,8): r=sorted((np.mean(v),k[1:]) for k,v in R.items() if k[0]==n); print(n,'passes:',[(round(float(a),3),k) for a,k in r[:4]],'plain',round(float(np.mean(R[n,0,0])),3),flush=True)
