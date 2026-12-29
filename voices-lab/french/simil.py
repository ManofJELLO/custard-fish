# how alike the speakers are in pitch, pace and tone; the most alike group of 4 among the cleaner ones
import sys,os,json,itertools; sys.path[:0]=[os.path.expanduser('~/.cache/fsc-vctk'),os.path.expanduser('~/.cache/fsc-aaf')]
import numpy as np,soundfile as sf; from hear import who,pitch; from spk import TX,R; from scipy.signal import resample_poly
from multiprocessing import Pool
def one(s):
    fs=sorted(f[:-4] for f in os.listdir(R+f'speech/train/yaounde/read/{s}')); A=[];syl=0;sec=0
    for k in fs:
        t=TX.get(k,''); 
        if len(t.split())<4: continue
        a,sr=sf.read(R+f'speech/train/yaounde/read/{s}/{k}.wav'); e=np.sqrt(np.convolve(a*a,np.ones(320)/320,'same')); on=np.flatnonzero(e>e.max()*.06); d=(on[-1]-on[0])/sr
        if not 1.5<d<10: continue
        import re; syl+=len(re.findall(r'[aeiouyà-ü]+',re.sub(r'e(s|nt)?\b','',t))); sec+=d
        if len(A)<14: A.append(resample_poly(a,441,160))
    x=np.concatenate(A); p,r,h=pitch(x); return s,[p,r,h,syl/sec],who(x).tolist()
if __name__=='__main__':
    q=[x[0] for x in json.load(open('spk.json')) if x[4]<-42]
    with Pool(4) as P: Z=P.map(one,q)
    json.dump(Z,open('simil.json','w'))
    for lo,hi,n in((195,300,'women'),(80,160,'men')):
        G=[z for z in Z if lo<z[1][0]<hi]; f=np.array([[12*np.log2(z[1][0]),z[1][1],z[1][2],z[1][3]] for z in G]); sd=f.std(0); w=np.array([z[2] for z in G]); S=w@w.T; print(n,len(G),'spread: pitch %.1f semitones, range %.1f, clear %.1f, pace %.2f syllables/s; alike %.2f'%(*sd,S[np.triu_indices(len(G),1)].mean()))
        best=[]
        for c in itertools.combinations(range(len(G)),4):
            i=list(c); far=np.mean([np.linalg.norm((f[a]-f[b])/sd) for a,b in itertools.combinations(i,2)]); al=np.mean([S[a,b] for a,b in itertools.combinations(i,2)]); best.append((far-4*al,far,al,i))
        for b in sorted(best)[:3]: print('  ',[G[i][0] for i in b[3]],'apart %.2f alike %.2f'%b[1:3],[[round(x,1) for x in G[i][1]] for i in b[3]])
        r=[x for x in best]; print('   a usual four: apart %.2f alike %.2f'%(np.mean([x[1] for x in r]),np.mean([x[2] for x in r])))
