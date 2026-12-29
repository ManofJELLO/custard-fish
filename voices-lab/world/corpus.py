# one way in for every collection of recordings: CORPUS=egypt|korea|yaounde -> people {name: [(clip, text)]}, load(clip) at 44.1 kHz
import os,sys,json,re,unicodedata; W0=os.path.expanduser('~/.cache/fsc-world/'); V=os.path.expanduser('~/.cache/fsc-vctk'); AAF=os.path.expanduser('~/.cache/fsc-aaf'); sys.path[:0]=[V,AAF,W0]
C_NAME=os.environ.get('CORPUS','egypt'); HOME=W0+C_NAME+'/' if C_NAME!='yaounde' else AAF+'/'; os.makedirs(HOME+'clean',exist_ok=True)
LANG_={'egypt':'ar','korea':'ko','yaounde':'fr'}[C_NAME]
def plain(t): return not re.search(r'[\d<\[(*%&/A-Za-z]' if LANG_!='fr' else r'[\d<\[(*]',t)
if C_NAME=='egypt':
    J=json.load(open(W0+'ar_eg.people.json')); PATH=lambda k:W0+f'fleurs/ar_eg/train/{k}.wav'; PEOPLE={p:[(k,t) for k,t in c if plain(t)] for p,c in J.items()}
elif C_NAME=='korea':
    J=json.load(open(W0+'korea.people.json')); PATH=lambda k:W0+f'korea/wav/{k}.wav'; PEOPLE={p:[(k,t) for k,t in c if plain(t)] for p,c in J.items()}
else:
    from spk import TX,R as REC; PATH=lambda k:REC+f'speech/train/yaounde/read/{k[:-5]}/{k}.wav'; w=json.load(open(HOME+'who.json')); ck=sorted(json.load(open(HOME+'clean.json'))); PEOPLE={g[0]+'_'+s:[(k,TX[k]) for k in ck if k.startswith(s)] for g in 'FM' for s in w[g]}
TEXT={k:t for c in PEOPLE.values() for k,t in c}
