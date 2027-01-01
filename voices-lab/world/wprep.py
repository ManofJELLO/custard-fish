# clean a corpus's best people: CORPUS=egypt wprep.py 10   (that many women and men, quietest rooms first)
from corpus import *; import clean as K; from clean import *; import soundfile as sf
def load(k): a,sr=sf.read(PATH(k)); return sosfilt(HP2,resample_poly(a,147,160) if sr==48000 else resample_poly(a,441,sr//100))
K.load=load
def room(s):
    L=[];hi=[]
    for k,_ in PEOPLE[s][:40]: a,sr=sf.read(PATH(k)); e=np.sqrt(np.convolve(a*a,np.ones(sr//50)/(sr//50),'same')[::sr//100]+1e-14); sp=np.percentile(e,90); L.append(20*np.log10(np.percentile(e,5)/sp)); a=resample_poly(a,1,3) if sr==48000 else resample_poly(a,160,441) if sr==44100 else a; X=np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(a,512)[::160]*np.hanning(512)))**2; X=X[X.sum(1)>np.percentile(X.sum(1),60)].mean(0); hi.append(10*np.log10(X[190:250].sum()/X[3:].sum()+1e-9))
    return s,max(-60,float(np.median(L))),float(np.median(hi))
if __name__=='__main__':
    os.chdir(HOME); n=int(sys.argv[1])
    with Pool(4) as P:
        U={}
        for s,c in PEOPLE.items(): d=[(sf.info(PATH(k)).duration,k) for k,_ in c]; U[s]=[k for x,k in sorted([q for q in d if 2.5<q[0]<10.5],reverse=True)[:44]]
        ok=[s for s in PEOPLE if len(U[s])>=(18 if s[0]=='F' else 12)]; r=sorted(P.map(room,ok),key=lambda x:x[1]); [print('%s room %.0f dB, 6-7.8k %.0f dB, clips %d'%(*x,len(U[x[0]]))) for x in r]
        few=sum(x[0][0]=='M' for x in r)<=n; r=[x for x in r if x[2]>(-55 if few and x[0][0]=='M' else -41)]; J={g:[x[0] for x in r if x[0][0]==g][:n] for g in 'FM'}; json.dump(J,open('who.json','w')); print(J); S=J['F']+J['M']
        no=dict(zip(S,P.map(hiss,[U[s] for s in S],chunksize=1))); R=dict(P.imap_unordered(one,[(k,no[s],None) for s in S for k in U[s]],chunksize=8))
    json.dump({k:v for k,v in R.items() if v},open('clean.json','w')); print({s:sum(bool(R[k]) for k in U[s]) for s in S})
