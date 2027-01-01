# Vibravox (CC BY 4.0, Cnam-LMSSC): who speaks which row, read from the parquet files' small columns only
import os,json,pyarrow.parquet as pq; from huggingface_hub import HfFileSystem; from concurrent.futures import ThreadPoolExecutor
H=os.path.expanduser('~/.cache/fsc-world/france/'); fs=HfFileSystem(token=False); D='datasets/Cnam-LMSSC/vibravox/speech_clean/'
fl=sorted(x['name'] for x in fs.ls(D,detail=True) if x['name'].endswith('.parquet')); print(len(fl))
def one(f):
    for k in range(4):
        try:
            with fs.open(f,block_size=2**20) as h: p=pq.ParquetFile(h); n=[p.metadata.row_group(i).num_rows for i in range(p.num_row_groups)]; t=p.read(columns=['gender','speaker_id','sentence_id','duration','raw_text']).to_pylist(); return f,n,t
        except Exception as e: err=e
    raise err
with ThreadPoolExecutor(4) as X: R=list(X.map(one,fl))
json.dump(R,open(H+'meta.json','w')); import collections
S=collections.defaultdict(lambda:[0,0,set()])
for f,n,t in R:
    for r in t: s=S[r['gender'],r['speaker_id']]; s[0]+=1; s[1]+=r['duration']; s[2].add(f)
print(len(S),collections.Counter(k[0] for k in S)); print('row groups',R[0][1][:5],len(R[0][1]))
for k,s in list(S.items())[:8]: print(k,s[0],round(s[1]/60,1),'min',len(s[2]),'files')
