# volume in each language, from the app's own output: first to last third of each line, against F5 and M5 saying the same line
import os,glob,collections,numpy as np,soundfile as sf; from multiprocessing import Pool; from scipy.signal import butter,sosfilt
D=os.path.expanduser('~/.cache/fsc-world/all31/'); HP=butter(2,120,'hp',fs=44100,output='sos'); SH=butter(1,1500,'hp',fs=44100,output='sos')
def one(f):
    a,_=sf.read(f); a=sosfilt(HP,a); a=a+.58*sosfilt(SH,a); w=np.hanning(2205); e=10*np.log10(np.convolve(a*a,w/w.sum(),'same')[::441]+1e-12); t=e.max(); k=np.array([i for i in range(6,len(e)-6) if e[i]==e[i-6:i+7].max() and e[i]>t-25]); l,v,i=os.path.basename(f)[:-4].split('-')
    if len(k)<6: return None
    p=e[k]; x=(k-k[0])/(k[-1]-k[0]); m=lambda lo,hi:10*np.log10((10**(p[(x>=lo)&(x<=hi)]/10)).mean()); return l,v,i,m(.66,1)-m(0,.34)
if __name__=='__main__':
    with Pool(5) as P: R=[r for r in P.map(one,glob.glob(D+'*.wav'),chunksize=40) if r]
    d={(l,v,i):x for l,v,i,x in R}; vs=sorted({v for _,v,_ in d}); ls=sorted({l for l,_,_ in d}); O=collections.defaultdict(list)
    for (l,v,i),x in d.items():
        b=[d[l,q,i] for q in('F5','M5') if (l,q,i) in d]
        if b: O[v,l].append(x-np.mean(b)); O[v,'raw'].append(x)
    for v in vs:
        a={l:np.mean(O[v,l]) for l in ls if O[v,l]}; w=sorted(a,key=lambda l:-a[l])[:4]; r=np.array(O[v,'raw']); print('%-19s first to last third: mean %+.1f dB, 1 line in 20 above %+.1f, lines swelling over 4 dB %.1f%% | most against F5/M5: %s'%(v,r.mean(),np.percentile(r,95),100*(r>4).mean(),' '.join('%s %+.1f'%(l,a[l]) for l in w)))
