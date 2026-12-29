# more speakers through prep.py's cleaning: prep2.py ctell1-17 ctell2-24
from prep import *
if __name__=='__main__':
    os.chdir(A); W=sys.argv[1:]; J=json.load(open('clean.json')); P_={}
    for s in W:
        c=[]
        for f in sorted(os.listdir(f'x/African_Accented_French/speech/train/yaounde/read/{s}')):
            k=f[:-4]; d=sf.info(f'x/African_Accented_French/speech/train/yaounde/read/{s}/{f}').duration; t=TX.get(k,'')
            if 2.5<d<9 and len(t.split())>=4 and not re.search(r'[\d<\[(*]',t): c.append((d,k))
        P_[s]=[k for d,k in sorted(c,reverse=True)[:44]]
    with Pool(4) as P:
        no=dict(zip(P_,P.map(hiss,list(P_.values()),chunksize=1))); R=dict(P.imap_unordered(one,[(k,no[s],None) for s in P_ for k in P_[s]],chunksize=8))
    J.update({k:v for k,v in R.items() if v}); json.dump(J,open('clean.json','w')); print({s:sum(bool(R[k]) for k in P_[s]) for s in P_})
