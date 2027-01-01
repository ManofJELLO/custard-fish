# Vibravox: the headset microphone of the women in the test and validation parts, one file a clip
import os,json,io,pyarrow.parquet as pq; from huggingface_hub import HfFileSystem; from concurrent.futures import ThreadPoolExecutor
H=os.path.expanduser('~/.cache/fsc-world/france/'); fs=HfFileSystem(token=False); R=[r for r in json.load(open(H+'meta.json')) if '/train-' not in r[0]]
def one(r):
    f,n,t=r; done=H+'raw/'+os.path.basename(f)+'.json'
    if os.path.exists(done): return json.load(open(done))
    for k in range(5):
        try:
            o=[]; i=0
            with fs.open(f,block_size=2**22) as h:
                p=pq.ParquetFile(h)
                for g in range(p.num_row_groups):
                    a=p.read_row_group(g,columns=['audio.headset_microphone']).column(0).to_pylist()
                    for x in a:
                        m=t[i]; i+=1
                        if m['gender']!='female': continue
                        b=x['bytes']; k_=f"{m['speaker_id']}_{m['sentence_id']}"; e='.flac' if b[:4]==b'fLaC' else '.wav'; open(H+'raw/'+k_+e,'wb').write(b); o.append((k_+e,m['speaker_id'],m['raw_text'],m['duration']))
            json.dump(o,open(done,'w')); print(os.path.basename(f),len(o),flush=True); return o
        except Exception as e: err=e; print('again',os.path.basename(f),repr(e)[:120],flush=True)
    raise err
with ThreadPoolExecutor(3) as X: A=[y for x in X.map(one,R) for y in x]
json.dump(A,open(H+'clips.json','w')); print('done',len(A),len({a[1] for a in A}))
