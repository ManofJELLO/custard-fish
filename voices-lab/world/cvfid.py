# Common Voice: every speaker with enough clips; rate, how high the sound really goes, treble in s sounds, the room. cvfid.py arF arM my br
import os,sys,csv,glob,json,collections,numpy as np,soundfile as sf; from multiprocessing import Pool; W=os.path.expanduser('~/.cache/fsc-world/cv/'); csv.field_size_limit(10**9)
def rows(c):
    o=[]
    for t in sorted(glob.glob(W+c+'/**/*.tsv',recursive=True)):
        d=os.path.dirname(t)+'/clips/'
        o+=[dict(r,file=d+r['path']) for r in csv.DictReader(open(t,encoding='utf8'),delimiter='\t',quoting=csv.QUOTE_NONE) if os.path.exists(d+r['path'])]
    return o
def look(f): # one clip: rate, seconds, s sounds 8-12k and 12-15k against 4-8k, haze and room
    try: x,sr=sf.read(f)
    except Exception: return None
    x=x if x.ndim==1 else x.mean(1); N=int(sr*.023)
    if len(x)<sr or np.abs(x).max()<.01: return None
    X=np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x,N)[::N//4]*np.hanning(N)))**2; q=np.fft.rfftfreq(N,1/sr); b=lambda lo,hi:X[:,(q>=lo)&(q<hi)].sum(1)+1e-14; e=b(80,8000); on=e>np.percentile(e,95)*.01
    hs=on&(b(4000,8000)>2*b(80,2000)); g=lambda lo,hi:float(np.median(10*np.log10(b(lo,hi)[hs]/b(4000,8000)[hs]))) if hs.sum()>4 else None
    return sr,len(x)/sr,g(8000,12000),g(12000,15000),float(10*np.log10(np.percentile(e,5)/np.percentile(e,95))),float((np.abs(x)>.985).mean())
def spk(a): s,fs=a; r=[z for z in map(look,fs[:24]) if z]; return s,r
if __name__=='__main__':
    for c in sys.argv[1:]:
        R=rows(c); by=collections.defaultdict(list); [by[r['client_id']].append(r) for r in R]; big={s:v for s,v in by.items() if len(v)>=20}; print(f'== {c}: {len(R)} clips, {len(by)} speakers, {len(big)} with 20 clips or more',collections.Counter(v[0]['gender'] for v in big.values()),flush=True)
        with Pool(6) as p: Z=dict(p.map(spk,[(s,[r['file'] for r in v[::max(1,len(v)//24)]]) for s,v in big.items()],chunksize=1))
        md=lambda v:float(np.median(v)) if v else -99.; T=[]
        for s,r in Z.items():
            if not r: continue
            T.append(dict(id=s,g=(big[s][0]['gender'] or '?')[:4],n=len(big[s]),sr=collections.Counter(x[0] for x in r).most_common(2),secs=md([x[1] for x in r]),hi=md([x[2] for x in r if x[2] is not None]),top=md([x[3] for x in r if x[3] is not None]),room=md([x[4] for x in r]),clip=max(x[5] for x in r),acc=big[s][0]['accents'][:30]))
        T.sort(key=lambda t:-t['hi']); json.dump(T,open(W+c+'.json','w'))
        for t in T[:45]: print('%s %s clips %3d %s %.1f s | s sounds 8-12k %.0f, 12-15k %.0f | room %.0f dB %s'%(t['id'][:8],t['g'],t['n'],'+'.join(f'{a}x{b}' for a,b in t['sr']),t['secs'],t['hi'],t['top'],t['room'],t['acc']),flush=True)
        print('   full treble (8-12k above -12) and room under -35:',sum(t['hi']>-12 and t['room']<-35 for t in T),'of',len(T))
