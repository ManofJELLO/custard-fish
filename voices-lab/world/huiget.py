# HUI others_Clean: 60 clips of 3-10 s a reader, in runs that lie together in the zip
import os,json,zipfile,collections; from huggingface_hub import HfFileSystem; from concurrent.futures import ThreadPoolExecutor
H=os.path.expanduser('~/.cache/fsc-world/germany/'); L=json.load(open(H+'zip.json')); by=collections.defaultdict(list); csv_=collections.defaultdict(list)
for f,s,c,o in L:
    k=f.split('/')[0]
    if f.endswith('.wav') and 3*88200<s<10*88200: by[k].append((o,f))
    if f.endswith('metadata.csv'): csv_[k].append(f)
S={k:sorted(v) for k,v in by.items() if len(v)>=30}; print(len(by),'readers,',len(S),'with 30 clips or more',{k:len(v) for k,v in S.items()},flush=True)
fs=HfFileSystem(token=False)
def one(k):
    v=S[k]; n=len(v); take=v if n<=60 else [x for q in(.1,.5,.8) for x in v[int(q*n):int(q*n)+20]]; os.makedirs(H+'raw/'+k,exist_ok=True)
    for t in range(4):
        try:
            with fs.open('datasets/iqrabatool/hui-audio-corpus-german-other-dataset/others_Clean.zip',block_size=2**22) as h:
                z=zipfile.ZipFile(h); T={}
                for c in csv_[k]:
                    for l in z.read(c).decode('utf8').splitlines():
                        p=l.split('|')
                        if len(p)>1: T[p[0].strip()]=p[1].strip()
                o=[]
                for _,f in take:
                    b=os.path.basename(f); q=H+'raw/'+k+'/'+b
                    if not os.path.exists(q): d=z.read(f); open(q,'wb').write(d)
                    if b[:-4] in T: o.append((k+'/'+b,k,T[b[:-4]]))
            print(k,len(take),'texts',len(o),flush=True); return o
        except Exception as e: err=e; print('again',k,repr(e)[:100],flush=True)
    raise err
with ThreadPoolExecutor(3) as X: A=[y for x in X.map(one,sorted(S)) for y in x]
json.dump(A,open(H+'clips.json','w')); print('done',len(A),flush=True)
