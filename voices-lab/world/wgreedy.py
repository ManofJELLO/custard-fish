# away from people by the straight way: from whoever is nearest, a step at a time
from waway import *
if __name__=='__main__':
    FT=torch.load(HOME+'fits10.pt'); FC_=faces(); tx=native(); f=HOME+'made.pt'; OUT=torch.load(f); names_=list(FC_); FM=np.array([FC_[n] for n in names_]); pr=[(tx[0],LANG_),(tx[3],LANG_),(tx[5],LANG_),(EN[1],'en'),(EN[2],'en'),(EN[3],'en')]
    for g in os.environ.get('ONLY','FM'):
        ns=[n for n in FT if n[0]==g]; b,bd=OUT[g+'+0.6']; mean=sum(FT[n][0] for n in ns)/len(ns); c={n:0. for n in ns}; w0=None; best=None; ref=shorts_(b,bd); step=.12
        for it in range(16):
            s=unit(b+sum(c[n]*(FT[n][0]-mean) for n in ns)); A=[a for t,l in pr for a in talk_(s,bd,[t],l)]; w=who(np.concatenate(A)); w0=w if w0 is None else w0; q=FM@w; j=int(q.argmax()); m=mos(A); st=streak(A); r=dict(near=float(q[j]),own=float(w@w0),m=m,st=st[1],s=s,c=dict(c)); r['cost']=1.2*max(r['near'],.45)+.3*max(0,.75-r['own'])+.25*max(0,3.9-m[1])+.2*max(0,3.55-m[0])+.004*max(0,st[1]-6)+.6*max(0,float((preset@w).max())-.5)
            if best is None or r['cost']<best['cost']: best=r
            print(C_NAME,g,it,'nearest %.2f %s own %.2f speech %.2f background %.2f scratch %.0f%% cost %.3f'%(q[j],names_[j],r['own'],*m,st[1],r['cost']),flush=True)
            if r['near']<.46 or r['own']<.6: break
            t=np.exp((q-q.max())/.04); 
            for k,n in enumerate(names_):
                if n in c: c[n]-=step*t[k]
        print('    short phrases off by',[abs(len(q)-len(r)) for q,r in zip(shorts_(best['s'],bd),ref)]); s=best['s']; d=paced(s,bd); OUT[g+' away']=(s,d); score(f'{C_NAME} {g} away',s,d,FC_,tx); torch.save(OUT,f)
