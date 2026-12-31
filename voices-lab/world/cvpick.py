# the good speakers of a set: where their sound stops, and whether two names are one person
import sys; from cvfid import *; sys.path.insert(0,os.path.expanduser('~/.cache/fsc-vctk'))
from scipy.signal import resample_poly
def top(a): # kHz up to which s sounds stay within 35 dB of their loudest band; and the voice's print
    from hear import who
    s,fs=a; H=[];V=[]
    for f in fs[:20]:
        x,sr=sf.read(f); N=int(sr*.023); X=np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x,N)[::N//4]*np.hanning(N)))**2; q=np.fft.rfftfreq(N,1/sr); b=lambda lo,hi:X[:,(q>=lo)&(q<hi)].sum(1)+1e-14; e=b(80,8000); hs=(e>np.percentile(e,95)*.01)&(b(4000,8000)>2*b(80,2000))
        if hs.sum()>4: m=np.array([10*np.log10(X[hs][:,(q>=k)&(q<k+500)].mean()+1e-14) for k in range(4000,int(sr/2)-499,500)]); ok=np.flatnonzero(m>m.max()-35); H.append(4+.5*(ok[-1]+1))
        if len(V)<8: V.append(who(resample_poly(x/np.sqrt((x**2).mean()+1e-9)*.06,441,sr//100)))
    v=np.mean(V,0); return s,float(np.median(H)) if H else 0.,v/np.linalg.norm(v)
if __name__=='__main__':
    for c in sys.argv[1:]:
        T=[t for t in json.load(open(W+c+'.json')) if t['hi']>-13 and t['room']<-37 and t['clip']<.002]; by=collections.defaultdict(list); [by[r['client_id']].append(r['file']) for r in rows(c)]
        with Pool(6) as p: Z={s:(h,v) for s,h,v in p.map(top,[(t['id'],by[t['id']]) for t in T],chunksize=1)}
        for t in T: t['top_khz']=Z[t['id']][0]; near=max([(float(Z[t['id']][1]@Z[u['id']][1]),u['id'][:8]) for u in T if u is not t] or [(0,'')]); t['near']=near
        T.sort(key=lambda t:-t['top_khz']); json.dump(T,open(W+c+'.good.json','w')); print('==',c,len(T),'good speakers')
        for t in T[:34]: print(t['id'][:8],t['g'],'clips',t['n'],t['sr'][0][0],'sound up to %.1f kHz, s 8-12k %.0f, room %.0f, most like %s %.2f'%(t['top_khz'],t['hi'],t['room'],t['near'][1],t['near'][0]),t['acc'][:24],flush=True)
