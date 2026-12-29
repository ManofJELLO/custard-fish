# who speaks: FLEURS has no speaker names, so clips are grouped by voice (CAM++), women and men apart
import sys,os,json,numpy as np,soundfile as sf; sys.path[:0]=[os.path.expanduser('~/.cache/fsc-vctk')]
from multiprocessing import Pool; from scipy.signal import resample_poly
def one(f):
    from hear import who
    a,sr=sf.read(f); e=np.sqrt(np.convolve(a*a,np.ones(320)/320,'same')[::160]+1e-14); sp=np.percentile(e,90); x=who(resample_poly(a/(sp+1e-9)*.08,441,160)); return np.asarray(x,'f')/np.linalg.norm(x),float(20*np.log10(np.percentile(e,5)/sp)),len(a)/sr
if __name__=='__main__':
    c=sys.argv[1]; T=[l.rstrip('\n').split('\t') for l in open(f'fleurs/{c}.tsv',encoding='utf8')]; T=[t for t in T if os.path.exists(f'fleurs/{c}/train/{t[1]}')]
    with Pool(6) as p: R=p.map(one,[f'fleurs/{c}/train/{t[1]}' for t in T],chunksize=16)
    from scipy.cluster.hierarchy import linkage,fcluster
    out={}
    for g in('FEMALE','MALE'):
        ix=[i for i,t in enumerate(T) if t[6]==g]; X=np.stack([R[i][0] for i in ix]); L=fcluster(linkage(X,'average',metric='cosine'),.45,'distance')
        G=sorted({l:[ix[j] for j in np.flatnonzero(L==l)] for l in set(L)}.values(),key=len,reverse=True); G=[q for q in G if len(q)>=12]
        cs=[X[[ix.index(i) for i in q]].mean(0) for q in G]; cs=[x/np.linalg.norm(x) for x in cs]
        for n,q in enumerate(G):
            near=max([float(cs[n]@cs[m]) for m in range(len(G)) if m!=n] or [0]); print(c,g,n,'clips',len(q),'%.0f s, noise %.0f dB, alike within %.2f, nearest other %.2f'%(sum(R[i][2] for i in q),np.median([R[i][1] for i in q]),np.mean([float(R[i][0]@cs[n]) for i in q]),near),flush=True); out[f'{g[0]}{n}']=[(T[i][1][:-4],T[i][2]) for i in q]
        print(c,g,'in small groups:',len(ix)-sum(map(len,G)))
    json.dump(out,open(f'{c}.people.json','w'))
