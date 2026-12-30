# how good a collection's recordings are: rate, treble in s sounds, room; by speaker
import os,sys,collections,numpy as np,soundfile as sf; from multiprocessing import Pool; W0=os.path.expanduser('~/.cache/fsc-world/')
def one(a):
    s,fs=a; r=[];n=[]
    for f in fs[:25]:
        x,sr=sf.read(f); N=int(sr*.023); X=np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x,N)[::N//4]*np.hanning(N)))**2; q=np.fft.rfftfreq(N,1/sr); b=lambda lo,hi:X[:,(q>=lo)&(q<hi)].sum(1)+1e-14; hs=(b(4000,8000)>3*b(80,2000))&(b(4000,8000)>np.percentile(b(80,8000),95)*.01); r+=list(10*np.log10(b(8000,14000)[hs]/b(4000,8000)[hs])); e=b(80,16000); n.append(10*np.log10(np.percentile(e,5)/np.percentile(e,95)))
    return s,len(fs),sr,float(np.median(r)) if len(r)>5 else -99.,float(np.median(n))
if __name__=='__main__': # CORPUS=spanish ALL=1 nfid.py 2   (that many women and men of each country into pick.json: full treble, enough clips, then the quietest room)
    os.environ['ALL']='1'; from corpus import PEOPLE,PATH,HOME,C_NAME; import json; n=int(sys.argv[1]) if len(sys.argv)>1 else 0
    with Pool(4) as p: R=sorted(p.map(one,[(s,[PATH(k) for k,_ in c]) for s,c in PEOPLE.items()]),key=lambda x:(x[0][:3],x[4]))
    for x in R: print('%s clips %d, %d Hz, esses 8-14k against 4-8k %.0f dB, quiet %.0f dB'%x)
    if n:
        J=[]; [J.append(x[0]) for x in R if x[3]>-12 and x[4]<-45 and x[1]>=30 and x[2]>=44100 and sum(j[:3]==x[0][:3] for j in J)<n]; json.dump(J,open(HOME+'pick.json','w')); print(len(J),J)
