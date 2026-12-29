import json,os,re,sys,collections,unicodedata; from faster_whisper import WhisperModel
L=os.path.expanduser('~/.cache/fsc-world/listen/check/'); T=json.load(open(L+'t.json')); w=WhisperModel('large-v3-turbo',device='cpu',compute_type='int8',cpu_threads=6)
def n(s): return ''.join(c for c in unicodedata.normalize('NFKD',s.lower()) if unicodedata.category(c)[0]=='L').replace('أ','ا').replace('ة','ه')
def ed(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a):
        p,d[0]=d[0],i+1
        for j,y in enumerate(b): p,d[j+1]=d[j+1],min(d[j+1]+1,d[j]+1,p+(x!=y))
    return d[-1]
E=collections.defaultdict(lambda:[0,0,[]])
for k,t in T.items():
    v,own,l,i=k.rsplit('_',3); h=' '.join(s.text for s in w.transcribe(__import__('soundfile').read(L+k+'.wav',dtype='float32')[0],language=l,condition_on_previous_text=False)[0]); a,b=n(t),n(h); q=ed(a,b); r=E[(v,l)]; r[0]+=q; r[1]+=len(a); r[2]+=[h] if q>2 else []
for k,r in E.items(): print(*k,'letters wrong %.1f%%'%(100*r[0]/r[1]),r[2][:2],flush=True)
