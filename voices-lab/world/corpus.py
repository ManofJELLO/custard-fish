# one way in for every collection of recordings: CORPUS=egypt|korea|yaounde -> people {name: [(clip, text)]}, load(clip) at 44.1 kHz
import os,sys,json,re,unicodedata; W0=os.path.expanduser('~/.cache/fsc-world/'); V=os.path.expanduser('~/.cache/fsc-vctk'); AAF=os.path.expanduser('~/.cache/fsc-aaf'); sys.path[:0]=[V,AAF,W0]
C_NAME=os.environ.get('CORPUS','egypt'); HOME=W0+C_NAME+'/' if C_NAME!='yaounde' else AAF+'/'; os.makedirs(HOME+'clean',exist_ok=True)
LANG_={'egypt':'ar','korea':'ko','yaounde':'fr','nigeria':'en','spanish':'es','arabic':'ar','brazil':'pt','malaysia':'en','australia':'en','canada':'fr','france':'fr','germany':'de','russia':'ru','poland':'pl'}[C_NAME]; FULL=C_NAME not in('egypt','korea','yaounde')
def plain(t): return not re.search(r'[\d<\[(*%&/A-Za-z]' if LANG_ in('ar','ko') else r'[\d<\[(*]',t)
if C_NAME=='egypt':
    J=json.load(open(W0+'ar_eg.people.json')); PATH=lambda k:W0+f'fleurs/ar_eg/train/{k}.wav'; PEOPLE={p:[(k,t) for k,t in c if plain(t)] for p,c in J.items()}
elif C_NAME=='korea':
    J=json.load(open(W0+'korea.people.json')); PATH=lambda k:W0+f'korea/wav/{k}.wav'; PEOPLE={p:[(k,t) for k,t in c if plain(t)] for p,c in J.items()}
elif C_NAME=='nigeria': # 48 kHz: 'ngf_06136_0123' is a woman, 'ngm_' a man
    PATH=lambda k:HOME+f'wav/{k}.wav'; PEOPLE={}
    for g in('female','male'):
        for l in open(HOME+g+'.tsv',encoding='utf8'):
            k,t=l.rstrip('\n').split('\t')[:2]; t=t.strip()
            if plain(t) and os.path.exists(PATH(k)): PEOPLE.setdefault(g[0].upper()+k.split('_')[1],[]).append((k,t))
elif C_NAME=='spanish': # 48 kHz, six countries of Latin America: 'arf_00295_0001' is a woman of Argentina. pick.json (nfid.py): the best few of each country
    PATH=lambda k:HOME+f'wav/{k}.wav'; PEOPLE={}; PICK=set(json.load(open(HOME+'pick.json'))) if os.path.exists(HOME+'pick.json') and not os.environ.get('ALL') else None
    for c in('ar','cl','co','pe','pr','ve'):
        for g in('female','male'):
            if not os.path.exists(HOME+f'zip/{c}-{g}.tsv'): continue
            for l in open(HOME+f'zip/{c}-{g}.tsv',encoding='utf8'):
                q=l.rstrip('\n').split('\t'); k,t=q[0].strip(),q[-1].strip(); s_=g[0].upper()+c+k.split('_')[1]
                if plain(t) and (PICK is None or s_ in PICK) and os.path.exists(PATH(k)): PEOPLE.setdefault(s_,[]).append((k,t))
elif C_NAME in('arabic','brazil','malaysia','australia','canada'): # Common Voice: the speakers cvpick.py found good, most treble first
    import csv,glob; csv.field_size_limit(10**9); CV=W0+'cv/'; FILES={}; PEOPLE={}; PATH=lambda k:FILES[k]
    for c in{'arabic':('arF','arM'),'brazil':('br',),'malaysia':('my',),'australia':('au',),'canada':('ca',)}[C_NAME]:
        good={t['id']:t for t in json.load(open(CV+c+'.good.json')) if t['g'][:1] in('f','m') and t['sr'][0][0]==48000 and t['top_khz']>=13 and t['room']<-40}; [good.pop(i) for i in list(good) if any(good[i]['near'][0]>.6 and j[:8]==good[i]['near'][1] for j in good if j!=i)] # full quality only, and one name of two that sound like one person
        for f in sorted(glob.glob(CV+c+'/**/*.tsv',recursive=True)):
            for r in csv.DictReader(open(f,encoding='utf8'),delimiter='\t',quoting=csv.QUOTE_NONE):
                t=good.get(r['client_id']); p=os.path.dirname(f)+'/clips/'+r['path']
                if t and plain(r['sentence']) and os.path.exists(p): k=r['path'][:-4]; FILES[k]=p; PEOPLE.setdefault(t['g'][0].upper()+t['id'][:8],[]).append((k,r['sentence'].strip()))
elif C_NAME in('france','germany'): # Vibravox (48 kHz, women) and HUI's other readers (44.1 kHz, LibriVox): the ones fid2.py found good. HUI doesn't say who is a woman: by pitch, unclear ones out
    SKIP={'Kalynda','Kara_Shallenberg','Availle','Igor_Teaforay','Algy_Pug','Herman_Roskams','Lars_Rolander_(1942-2016)','Antoinette_Huting'} # perhaps not German by birth
    good={t['id']:('F' if C_NAME=='france' or t['f0']>180 else 'M' if t['f0']<150 else None) for t in json.load(open(HOME+'fid.json')) if t['khz']>=13 and t['hi']>-14 and t['room']<-40 and t['clip']<.002 and t['id'] not in SKIP}; FILES={}; PEOPLE={}; PATH=lambda k:FILES[k]
    for f,s_,t in ((a[0],a[1],a[2]) for a in json.load(open(HOME+'clips.json'))):
        if good.get(s_) and plain(t): k=os.path.splitext(os.path.basename(f))[0]; FILES[k]=HOME+'raw/'+f; PEOPLE.setdefault(good[s_]+s_,[]).append((k,t.strip()))
elif C_NAME in('russia','poland'): # LibriVox's readers (lvget, lvseg, lvtext: 44.1 kHz, text by whisper, only where it was sure); for Polish also PWr AZON's read sentences, its folders put together by voice (plwho)
    FILES={}; PEOPLE={}; PATH=lambda k:FILES[k]
    for f,(w,t,p) in json.load(open(HOME+'lvtext.json')).items():
        if p>-.35 and plain(t) and 20<len(t)<200: FILES[f[:-4]]=HOME+'raw/'+f; PEOPLE.setdefault(w,[]).append((f[:-4],t.strip()))
    if C_NAME=='poland':
        by={}; [by.setdefault(a[1],[]).append(a) for a in json.load(open(HOME+'clips.json'))]
        for w,fs_ in json.load(open(HOME+'people.json')).items():
            c=[a for x in zip(*[by[q]*(90//len(by[q])+1) for q in fs_]) for a in x]; c=list({a[0]:a for a in c}.values())[:80] # from every folder in turn
            for a in c:
                t=a[2].strip()
                if plain(t): k=a[0][:-4]; FILES[k]=HOME+'raw/'+a[0]; PEOPLE.setdefault(w,[]).append((k,t[0].upper()+t[1:]+('' if t[-1] in '.?!' else '.'))) # its texts have no capitals or stops
else:
    from spk import TX,R as REC; PATH=lambda k:REC+f'speech/train/yaounde/read/{k[:-5]}/{k}.wav'; w=json.load(open(HOME+'who.json')); ck=sorted(json.load(open(HOME+'clean.json'))); PEOPLE={g[0]+'_'+s:[(k,TX[k]) for k in ck if k.startswith(s)] for g in 'FM' for s in w[g]}
TEXT={k:t for c in PEOPLE.values() for k,t in c}
