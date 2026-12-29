import probe
from probe import *
probe_new=["Your parcel should arrive tomorrow morning, and somebody has to be home to sign for it.","Sorry, I could not reach the server. Do you want me to try again in five minutes?"]
K=[0,2,3,4]; scale=np.array([1.,1.,.15,1.])   # what counts as one step of each
GOALS={'F5-lower':('F5',0,-2),'F5-higher':('F5',0,2),'F5-brighter':('F5',2,3),'F5-softer':('F5',2,-2),
       'M5-lower':('M5',0,-2),'M5-higher':('M5',0,2),'M5-brighter':('M5',2,3),'M5-slower':('M5',3,.6)}
def new(style): return np.mean([measure(say(style,t,8,7)) for t in probe_new],0)
if __name__=='__main__':
    with Pool(6,init) as p:
        base={n:p.apply(job,(V[n],)) for n in('F5','M5')}; nb={n:p.apply(new,(V[n],)) for n in('F5','M5')}; out={}
        for g,(n,k,by) in GOALS.items():
            goal=base[n].copy(); goal[k]+=by; w=np.eye(10)[N.index(n)]; best=None; J=None
            for it in range(5):
                D=[]
                for i in range(10):
                    d=-w.copy(); d[i]+=1; D.append(d)      # towards voice i
                D=np.array(D); h=.12
                ys=np.array(p.map(job,[mix(w)]+[mix(w+h*d) for d in D],chunksize=1)); y=ys[0]
                err=((goal-y)[K]/scale); c=np.linalg.norm(err)
                if best is None or c<best[0]: best=(c,w.copy(),y)
                if c<.35: break
                J=((ys[1:]-y)[:,K]/scale/h).T
                a=np.linalg.solve(J.T@J+1.5*np.eye(10),J.T@err); a*=min(1,.45/np.linalg.norm(a)); w=w+a@D
            y=p.apply(job,(mix(w),)); c=np.linalg.norm((goal-y)[K]/scale)
            if c<best[0]: best=(c,w,y)
            z=p.apply(new,(mix(best[1]),)); out[g]=best[1].tolist()
            print(f'{g:12} wanted {np.round((goal-base[n])[K],2)} got {np.round((best[2]-base[n])[K],2)}  new sentences {np.round((z-nb[n])[K],2)}  | '+' '.join(f'{m}{x:+.2f}' for m,x in zip(N,best[1]) if abs(x)>.04),flush=True)
        json.dump(out,open(S+'steer.json','w'))
