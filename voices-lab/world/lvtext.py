# what the chosen LibriVox readers say, by whisper large-v3-turbo; clips it isn't sure of are dropped. lvtext.py russia ru
import sys,os,json,re,numpy as np,soundfile as sf; from scipy.signal import resample_poly; from faster_whisper import WhisperModel
c,l=sys.argv[1:3]; H=os.path.expanduser('~/.cache/fsc-world/'+c+'/')
WHO={'russia':dict(F='Лена_Сухая violin Helga35 Hanna_Ponomarenko T_Honcharyk Anastasiia_Solokha Irina_Grinberg Jane_Cazanova Maya_S Ryna Vilya_Levitskiy',M='Create Vladimir_Anyanov Victor_Seremet tovarisch Kazbek'),'poland':dict(F='Nina_Brown Jagoda Gosia_Leksandrówna Violet_B_Czaykowska Nela_Reinfuss',M='blazeiro Wojtek_Murawski krzys Mateusz_Wycislik')}[c]
sex={'lv_'+w:g for g,ws in WHO.items() for w in ws.split()}; A=[a for a in json.load(open(H+'lvclips.json')) if a[1] in sex]; out=H+'lvtext.json'; D=json.load(open(out)) if os.path.exists(out) else {}
M=WhisperModel('large-v3-turbo',device='cpu',compute_type='int8',cpu_threads=6); n=0
for f,w,_,sr in A:
    if f in D: continue
    x,s=sf.read(H+'raw/'+f); S,inf=M.transcribe(resample_poly(x,160,441).astype('f'),language=l,beam_size=3,condition_on_previous_text=False); S=list(S); t=' '.join(q.text.strip() for q in S); p=min([q.avg_logprob for q in S] or [-9]); D[f]=(sex[w]+w,t,p); n+=1
    if n%50==0: json.dump(D,open(out,'w'),ensure_ascii=False); print(n,f,round(p,2),t[:90],flush=True)
json.dump(D,open(out,'w'),ensure_ascii=False); import collections; ok={f:v for f,v in D.items() if v[2]>-.35 and not re.search(r'\d',v[1]) and 20<len(v[1])<200}; print(c,len(D),'heard,',len(ok),'sure',collections.Counter(v[0] for v in ok.values()))
