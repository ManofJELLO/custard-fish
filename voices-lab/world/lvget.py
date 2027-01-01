# a language's LibriVox readers (public domain): up to two parts each, the 128 kb/s files. lvget.py russia Russian
import sys,json,os,re,time,urllib.request,collections
H=os.path.expanduser('~/.cache/fsc-world/'+sys.argv[1]+'/'); J=json.load(open(os.path.expanduser('~/.cache/fsc-world/russia/readers.json')))[sys.argv[2]]; SKIP={'Foreign Girl','Linda Olsen Fitak','Roberto Antonio Muñoz','Eva K.','Lian Pang','Dorothy Godfrey-Smith','Cicorée'}
def get(u):
    for k in range(4):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0'}),timeout=180).read()
        except Exception as e: err=e; time.sleep(4)
    raise err
W=collections.Counter(u for v in J.values() for u in {p[2] for p in v[2]}); M={}; O=[]
for who,(n,sec,parts) in sorted(J.items(),key=lambda x:-x[1][1]):
    if who in SKIP or sec<800: continue
    parts=[p for p in parts if W[p[2]]==1]
    if not parts: print('only with others',who); continue
    books=list(dict.fromkeys(p[0] for p in parts)); take=[parts[0],parts[-1]] if len(books)>1 else [parts[len(parts)//3],parts[2*len(parts)//3]]; take=list({p[2]:p for p in take}.values())
    for b,no,u in take:
        try:
            if b not in M: M[b]=json.loads(get('https://archive.org/metadata/'+b))['files']
            stem=re.sub(r'_(64|128)kb$','',os.path.basename(u or '').replace('.mp3','')); c=[f for f in M[b] if f['name'].endswith('.mp3') and '64kb' not in f['name'] and re.sub(r'_128kb$','',f['name'][:-4])==stem]
            if not c: print('no file',who,b,u); continue
            f=sorted(c,key=lambda f:f.get('source')!='original')[0]; q=re.sub(r'\W+','_',who)+'__'+os.path.basename(f['name'])
            if not os.path.exists(H+'mp3/'+q): open(H+'mp3/'+q,'wb').write(get('https://archive.org/download/'+b+'/'+urllib.request.quote(f['name'])))
            O.append((q,who,b)); print(who,q,f.get('format'),f.get('bitrate'),round(int(f['size'])/1e6,1),'MB',flush=True)
        except Exception as e: print('ERR',who,b,repr(e)[:90],flush=True)
json.dump(O,open(H+'parts.json','w')); print('done',len(O),len({o[1] for o in O}))
