# PWr AZON (CC BY-SA 4.0, Wroclaw University of Science and Technology): read sentences only, at most 60 clips of 2.5-10.5 s a folder
import os,json,io,collections,re,soundfile as sf,pyarrow.parquet as pq; from huggingface_hub import HfFileSystem; from concurrent.futures import ThreadPoolExecutor
H=os.path.expanduser('~/.cache/fsc-world/poland/'); fs=HfFileSystem(token=False); R=json.load(open(H+'meta.json'))
fold=lambda m:re.sub(r'\W+','_',os.path.dirname(m['id_og']))[-60:]; C=collections.Counter(); W={}
for f,n,t in R:
    for m in t:
        k=fold(m); nl=len(m['transcript'])
        if m['id_og'].startswith('cz.') or 'komendy' in m['id_og'] or not 35<nl<170 or C[k]>=90 or re.search(r'\b(y+|e+|m+|hmh)\b',m['transcript']): continue
        C[k]+=1; W[m['id']]=(m['gender'][0].upper()+k,m['transcript'])
print(len(W),'clips',len(C),'folders',sum(v>=20 for v in C.values()),'with 20 or more',flush=True)
def one(r):
    f,n,t=r; done=H+'raw/'+os.path.basename(f)+'.json'
    if os.path.exists(done): return json.load(open(done))
    for q in range(5):
        try:
            o=[]; i=0
            with fs.open(f,block_size=2**23) as h:
                p=pq.ParquetFile(h)
                for g in range(p.num_row_groups):
                    if not any(m['id'] in W for m in t[i:i+n[g]]): i+=n[g]; continue
                    for x in p.read_row_group(g,columns=['audio']).column(0).to_pylist():
                        m=t[i]; i+=1
                        if m['id'] not in W: continue
                        b=x['bytes']; d=sf.info(io.BytesIO(b))
                        if 2.5<d.duration<10.5: open(H+'raw/'+m['id']+'.wav','wb').write(b); o.append((m['id']+'.wav',*W[m['id']],d.samplerate))
            json.dump(o,open(done,'w')); print(os.path.basename(f),len(o),flush=True); return o
        except Exception as e: err=e; print('again',repr(e)[:100],flush=True)
    raise err
with ThreadPoolExecutor(3) as X: A=[y for x in X.map(one,R) for y in x]
json.dump(A,open(H+'clips.json','w')); print('done',len(A),collections.Counter(a[3] for a in A),len({a[1] for a in A}),flush=True)
