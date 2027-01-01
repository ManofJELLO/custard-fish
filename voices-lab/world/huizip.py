# HUI-Audio-Corpus-German, others_Clean.zip (CC0, from LibriVox): list what's inside without fetching it all
import os,json,zipfile,collections; from huggingface_hub import HfFileSystem
H=os.path.expanduser('~/.cache/fsc-world/germany/'); fs=HfFileSystem(token=False)
with fs.open('datasets/iqrabatool/hui-audio-corpus-german-other-dataset/others_Clean.zip',block_size=2**23) as h: z=zipfile.ZipFile(h); L=[(i.filename,i.file_size,i.compress_size,i.header_offset) for i in z.infolist()]
json.dump(L,open(H+'zip.json','w')); print(len(L)); [print(x) for x in L[:12]]
S=collections.defaultdict(lambda:[0,0])
for f,s,_,_ in L:
    if f.endswith('.wav'): k=f.split('/')[1]; S[k][0]+=1; S[k][1]+=s
print(len(S)); [print(k,v[0],round(v[1]/88200/60),'min') for k,v in sorted(S.items(),key=lambda x:-x[1][1])]
