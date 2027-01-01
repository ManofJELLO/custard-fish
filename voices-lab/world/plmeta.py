import os,json,collections,pyarrow.parquet as pq; from huggingface_hub import HfFileSystem; from concurrent.futures import ThreadPoolExecutor
H=os.path.expanduser('~/.cache/fsc-world/poland/'); fs=HfFileSystem(token=False); D='datasets/czyzi0/pwr-azon-speech-dataset/data/'
fl=sorted(x['name'] for x in fs.ls(D,detail=True) if 'train-' in x['name'])
def one(f):
    with fs.open(f,block_size=2**20) as h: p=pq.ParquetFile(h); n=[p.metadata.row_group(i).num_rows for i in range(p.num_row_groups)]; return f,n,p.read(columns=['transcript','gender','id','id_og']).to_pylist()
with ThreadPoolExecutor(4) as X: R=list(X.map(one,fl))
json.dump(R,open(H+'meta.json','w')); print(len(fl),R[0][1][:4]); A=[r for _,_,t in R for r in t]; print(len(A),collections.Counter(a['gender'] for a in A)); [print(a) for a in A[::1100]]
