# where the volume moves: each sentence's loudness and its course (first, middle, last third), for crispness 0 to .6, in the voice's own language
from wlevel import *
def course(a):
    k,p=peaks(a); t=(k-k[0])/(k[-1]-k[0]+1e-9); m=lambda lo,hi:10*np.log10((10**(p[(t>=lo)&(t<=hi)]/10)).mean()); return 10*np.log10((10**(p/10)).mean()),m(0,.34),m(.33,.67),m(.66,1.)
if __name__=='__main__':
    FT=torch.load(HOME+'fits10.pt'); R={}
    for g in 'FM':
        ns=[n for n in FT if n[0]==g]; b=unit(sum(FT[n][0] for n in ns)/len(ns)); fin,fd=M[g+' away']; b2=unit(fin-.6*QUS) # the final voice with its crispness taken out again
        for k in(0,.2,.4,.6): R[f'{g} final, crisp {k}']=(unit(b2+k*QUS),fd)
    R['app British woman']=O4['gb-f']; R['app British man']=O4['gb-m2']; R['F5']=style('F5')
    for n,(s,d) in R.items():
        for l,tx in((LANG_,T_es),('en',T_en)):
            C=np.array([[course(a) for a in talk_(s,d,tx,l,seed=sd)] for sd in(1,2,3,4)]); L=C[:,:,0]; dr=C[:,:,3]-C[:,:,1]
            print('%-20s %s | sentence loudness: spread %.1f dB, same sentence said again %.1f | first to last third: mean %+.1f, from %+.1f to %+.1f'%(n,l,L.mean(0).std(),L.std(0).mean(),dr.mean(),np.percentile(dr,5),np.percentile(dr,95)),flush=True)
            if l=='es' and n in('F final, crisp 0.6','M final, crisp 0.6','F final, crisp 0','F5'): print('      ',' '.join('%+.1f'%x for x in L.mean(0)-L.mean()),flush=True)
    a,_=sf.read(W0+'listen/spanish.wav'); e=env(a); on=np.convolve(e>e.max()-38,np.ones(25),'same')>0; i=0; print('the sample itself: start s, loudness, thirds')
    while i<len(on):
        if on[i]:
            j=i
            while j<len(on) and on[j]: j+=1
            if j-i>90: print('  %.1f-%.1f  %.1f | %.1f %.1f %.1f'%(i/100,j/100,*course(a[i*441:j*441])))
            i=j
        i+=1
