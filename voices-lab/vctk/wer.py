import numpy as np,re,glob,os,sys,soundfile as sf; from scipy.signal import resample_poly as RS; from faster_whisper import WhisperModel; from contour import T
X=__import__('ast').literal_eval(open('pace.py').read().split('EX=')[1].split(chr(10))[0])
w=WhisperModel('small.en',device='cpu',compute_type='int8',cpu_threads=6); wd=lambda s:re.sub("[^a-z ]","",s.lower().replace('-',' ').replace('colour','color')).split()
def ed(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a):
        p,d[0]=d[0],i+1
        for j,y in enumerate(b): p,d[j+1]=d[j+1],min(d[j+1]+1,d[j]+1,p+(x!=y))
    return d[-1]
hear=lambda a:' '.join(s.text for s in w.transcribe(a.astype('float32'),language='en',condition_on_previous_text=False)[0])
for n in ['o2-gb-m2']:
    e=k=extra=0; bad=[]
    for t in ['x0','x1','x2','x3','x4','x5','002','006','010','013','015','017','020']:
        f=f'said/{n}_{t}'+('' if t[0]=='x' else '_1')+'.npy'
        if not os.path.exists(f): continue
        r=wd(X[int(t[1])] if t[0]=='x' else T[t]); h=wd(hear(RS(np.load(f).astype(np.float64),160,441))); q=ed(r,h); e+=q; k+=len(r); extra+=max(0,len(h)-len(r))
        if q>1: bad.append(' '.join(h))
    print(f'{n:12} words wrong {100*e/k:.1f}% of {k}, extra words {extra}',bad[:2],flush=True)

