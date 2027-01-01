# quality of a collection kept as clips.json (file, speaker, text): fid2.py france germany -> good.json
import sys; from cvfid import look; import cvpick; from cvpick import top; import os,json,collections,numpy as np,soundfile as sf; from multiprocessing import Pool; W0=os.path.expanduser('~/.cache/fsc-world/')
def f0(fs):
    o=[]
    for f in fs[:12]:
        x,sr=sf.read(f); x=x if x.ndim==1 else x.mean(1); x=x[:sr*8]; n=int(sr*.04)
        F=np.lib.stride_tricks.sliding_window_view(x,n)[::sr//50]; e=(F**2).sum(1); F=F[e>np.percentile(e,95)*.05]*np.hanning(n); X=np.fft.irfft(np.abs(np.fft.rfft(F,4*n))**2); X=X/X[:,:1]; lo,hi=int(sr/400),int(sr/60); k=X[:,lo:hi].argmax(1); o+=list(sr/(k+lo)[X[:,lo:hi].max(1)>.6])
    return float(np.median(o)) if o else 0.
def spk(a):
    s,fs=a; fs=fs[::max(1,len(fs)//24)]; r=[z for z in map(look,fs) if z]; md=lambda i:float(np.median([z[i] for z in r if z[i] is not None] or [-99])); _,h,v=top((s,fs)); return dict(id=s,sr=collections.Counter(z[0] for z in r).most_common(1)[0][0],hi=md(2),top12=md(3),room=md(4),clip=max(z[5] for z in r),khz=h,f0=f0(fs)),v
if __name__=='__main__':
    for c in sys.argv[1:]:
        by=collections.defaultdict(list); [by[a[1]].append(W0+c+'/raw/'+a[0]) for a in json.load(open(W0+c+'/'+os.environ.get('CLIPS','clips.json')))]
        with Pool(5) as p: Z=p.map(spk,list(by.items()),chunksize=1)
        for t,v in Z: t['n']=len(by[t['id']]); t['near']=max((float(v@u),q['id']) for q,u in Z if q is not t)
        T=sorted([t for t,_ in Z],key=lambda t:t['room']); json.dump(T,open(W0+c+'/'+os.environ.get('CLIPS','clips.json').replace('clips','fid'),'w')); print('==',c,len(T))
        for t in T: print('%-26s n %3d %d | up to %.1f kHz, s 8-12k %.0f 12-15k %.0f | room %.0f clip %.3f | %.0f Hz | like %s %.2f'%(t['id'][:26],t['n'],t['sr'],t['khz'],t['hi'],t['top12'],t['room'],t['clip'],t['f0'],t['near'][1][:14],t['near'][0]))
