import sys,os,json,re; V=os.path.expanduser('~/.cache/fsc-vctk'); A=os.path.expanduser('~/.cache/fsc-aaf'); sys.path[:0]=[V,A]
import clean as K; from clean import *; from spk import TX
def load(k): a,sr=sf.read(f'{A}/x/African_Accented_French/speech/train/yaounde/read/{k[:-5]}/{k}.wav'); return sosfilt(HP2,resample_poly(a,441,160))
K.load=load
if __name__=='__main__':
    os.chdir(A); r=sorted(json.load(open('spk.json')),key=lambda x:x[4]); W=[x[0] for x in r if x[6]>200][:10]; M=[x[0] for x in r if x[6]<150][:10]; J={'F':W,'M':M}; json.dump(J,open('who.json','w')); print(J)
    # 44 clips each: the longest up to 9 s, with 4 words or more
    P_={}
    for s in W+M:
        c=[]
        for f in sorted(os.listdir(f'x/African_Accented_French/speech/train/yaounde/read/{s}')):
            k=f[:-4]; d=sf.info(f'x/African_Accented_French/speech/train/yaounde/read/{s}/{f}').duration; t=TX.get(k,'')
            if 2.5<d<9 and len(t.split())>=4 and not re.search(r'[\d<\[(*]',t): c.append((d,k))
        P_[s]=[k for d,k in sorted(c,reverse=True)[:44]]
    with Pool(4) as P:
        no=dict(zip(P_,P.map(hiss,list(P_.values()),chunksize=1))); R=dict(P.imap_unordered(one,[(k,no[s],None) for s in P_ for k in P_[s]],chunksize=8))
    json.dump({k:v for k,v in R.items() if v},open('clean.json','w'))
    for s in P_: v=np.array([R[k] for k in P_[s] if R[k]]); print(s,len(v),'%.0f s, pauses cut %.2f'%(v[:,0].sum(),v[:,1].mean()))
