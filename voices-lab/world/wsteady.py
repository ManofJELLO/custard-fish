# a steadier voice: crispness k and the step away from people a, judged by how far each sentence's course of loudness is from what the steady voices do with the same sentence
from wlevel2 import *; from fidelity import esses
SD_=(1,2,3)
def courses(s,d): # voice x sentence: first, middle, last third against the sentence's own loudness; and that loudness
    r=[]; A_all=[]
    for l,tx in((LANG_,T_es),('en',T_en)):
        q=[]
        for sd in SD_: A=talk_(s,d,tx,l,seed=sd); q.append([course(a) for a in A]); A_all+=A if sd==SD_[0] else []
        r.append(np.array(q))
    r=np.concatenate(r,1); return r[:,:,1:]-r[:,:,:1],r[:,:,0],A_all
if __name__=='__main__':
    FT=torch.load(HOME+'fits10.pt'); FC_=faces(); FM=np.array(list(FC_.values())); REFV=[style('F5'),style('M5'),O4['gb-f'],O4['gb-m2']]; RC=[courses(*x)[0].mean(0) for x in REFV]; ref=np.mean(RC,0); nes=len(T_es)
    def tell(n,s,d):
        c,L,A=courses(s,d); e=c-ref[None]; u=lambda a,b:float(np.sqrt((e[:,a:b]**2).mean())); w=who(np.concatenate(A)); a=np.concatenate([x/np.sqrt((x**2).mean()+1e-12)*.06 for x in A]); print('%-26s wavers es %.1f en %.1f dB, worst %.1f | sharp %.1f vowels %.2f esses %.0f | pitch %.0f | nearest person %.2f'%(n,u(0,nes),u(nes,None),np.abs(e.mean(0)).max(),float(np.mean(sharp(a))),float(contrast(a)),esses(A),pitch(a)[0],float((FM@w).max())),flush=True)
    for n,x in zip(('F5','M5','app British woman','app British man'),REFV): tell(n,*x)
    for g in 'FM':
        base=M[g+'+0'][0]; far=unit(M[g+' away'][0]-.6*QUS); d=M[g+' away'][1]
        for a in(0,.5,1.):
            for k in(0,.3,.6): tell(f'{g} away {a} crisp {k}',unit(base+a*(far-base)+k*QUS),d)
