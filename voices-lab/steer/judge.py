import sys,re,json,numpy as np
from fast2 import *
from scipy.signal import resample_poly
from scipy.io import wavfile
import probe
from concurrent.futures import ThreadPoolExecutor
EN=[l[3:].strip() for l in open('say.txt') if l.startswith('en ') and not re.search(r'\d',l) and len(l)>12]+["The weather should stay dry until Thursday, though it will be cold in the mornings.","Could you check why the backup failed last night, and tell me whether anything important is missing?","Photosynthesis turns sunlight, water and carbon dioxide into sugar and oxygen.","She sells quite unusual jewellery beside the old harbour, mostly on weekends.","I moved the folder, renamed the files, and emptied the bin."]
import os,shutil
shutil.rmtree("clips",ignore_errors=True); os.makedirs("clips")
LIST=open("clips/list.tsv","w")
def cer(a,b):
    a,b=[re.sub(r'[^a-z0-9]','',x.lower()) for x in(a,b)]; r=list(range(len(b)+1))
    for i,c in enumerate(a):
        n=[i+1]
        for k,d in enumerate(b): n.append(min(r[k+1]+1,n[k]+1,r[k]+(c!=d)))
        r=n
    return r[-1],len(a)
V={v:[np.array(json.load(open(A+v+'.json'))[k]['data'],np.float32) for k in('style_ttl','style_dp')] for v in('F5','M5','F2')}
base={}
for kind,plan in [('','FFFFFFFF'),('','FrFrFrFr'),('','FFrrFrrr'),('','FFFFF'),('','FrFrF'),('','FFrFr'),('','FFFF'),('q7','FFFFFFFF'),('q7','FrFrFrFr'),('q7','FFrFr'),('q8','FFFFFFFF'),('nb','FFFFFFFF')]:
    SS=loadq(kind,4); e=n=0; ms=[]; tm=sp=0
    for v,(t,d) in V.items():
        for i,s in enumerate(EN):
            du,T,a=sayf(SS,s,plan,t,d); a=a[:int(du*44100)]; tm+=T.sum(); sp+=du
            f=f'{kind or "f32"}-{plan}-{v}-{i}.wav'; wavfile.write('clips/'+f,16000,(np.clip(np.concatenate([np.zeros(4800),resample_poly(a,160,441)*2,np.zeros(8000)]),-1,1)*32767).astype(np.int16)); LIST.write(f'{f}\t{s}\n'); LIST.flush(); ms.append(probe.measure(a))
            if i==0 and v!='F2': os.makedirs('judge',exist_ok=True); wavfile.write(f'judge/{v}-{kind or "f32"}-{plan}.wav',44100,(np.clip(a*2.2,-1,1)*32767).astype(np.int16))
    ms=np.array(ms); base.setdefault('m',ms); q=np.abs(ms-base['m']).mean(0)
    print(f'{kind or "32-bit":7}{plan:9} {sp/tm:5.1f}x  changes: pitch {q[0]:.2f} st, brightness {q[2]:.2f} dB, clearness {q[4]:.2f} dB (level {(ms-base["m"]).mean(0)[4]:+.2f})',flush=True)
