import pyarrow.parquet as pq,io,os,json,numpy as np,soundfile as sf,collections,sys; sys.path.insert(0,os.path.expanduser('~/.cache/fsc-vctk')); from multiprocessing import Pool
W0=os.path.expanduser('~/.cache/fsc-world/')
def part(i):
    o=[]; f=pq.ParquetFile(W0+f'korea/pq/{i}.parquet')
    for b in f.iter_batches(64):
        for r in b.to_pylist():
            a,sr=sf.read(io.BytesIO(r['audio']['bytes'])); k=f"{r['speaker_id']}_{r['id']}"; d=len(a)/sr
            if 2.5<d<10.5: sf.write(W0+f'korea/wav/{k}.wav',a,sr,subtype='PCM_16'); o.append((str(r['speaker_id']),k,r['text'],d))
    return o
def pit(a):
    import parselmouth; s,c=a; P=[]
    for k in c[:8]: x,sr=sf.read(W0+f'korea/wav/{k}.wav'); q=parselmouth.Sound(x,sr).to_pitch_ac(pitch_floor=65,pitch_ceiling=400).selected_array['frequency']; q=q[q>0]; P+=[np.median(q)] if len(q)>20 else []
    return s,float(np.median(P))
if __name__=='__main__':
    print(pq.ParquetFile(W0+'korea/pq/0.parquet').schema_arrow.names)
    with Pool(3) as p:
        by=collections.defaultdict(list); T={}
        for o in p.map(part,range(6),chunksize=1):
            for s,k,t,d in o: by[s].append(k); T[k]=t
        ph=p.map(pit,list(by.items()))
    out={('F' if h>165 else 'M')+s:[(k,T[k]) for k in by[s]] for s,h in ph if not 150<h<=165}; print(len(by),'people; women',sum(x[0]=='F' for x in out),'men',sum(x[0]=='M' for x in out),'unclear',[(s,round(h)) for s,h in ph if 150<h<=165]); json.dump(out,open(W0+'korea.people.json','w')); print(list(T.items())[:2])
