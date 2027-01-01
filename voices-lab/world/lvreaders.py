import urllib.request,urllib.parse,json,re,time,collections,html
def get(u):
    for k in range(3):
        try: return urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0'}),timeout=90).read().decode('utf8','replace')
        except Exception as e: time.sleep(3)
    return ''
# the reader of every section, as LibriVox's own book feed gives it
out={}
for lang,c in(('Russian','(rus OR Russian)'),('Polish','(pol OR Polish)')):
    r=json.loads(get('https://archive.org/advancedsearch.php?q='+urllib.parse.quote(f'collection:librivoxaudio AND language:{c}')+'&fl[]=identifier&fl[]=title&rows=1000&output=json'))['response']; R=collections.defaultdict(lambda:[0,0,[]]); miss=0
    for d in r['docs']:
        t=d['title']; t=re.sub(r'\s*\(.*?\)\s*','',t if isinstance(t,str) else t[0]).strip(); b=[]
        for q in(t,t.split(' - ')[0],t.split(':')[0]):
            j=get('https://librivox.org/api/feed/audiobooks/?format=json&extended=1&title='+urllib.parse.quote('^'+q[:60]))
            try: b=[x for x in json.loads(j).get('books',[]) if x.get('language')==lang]
            except Exception: b=[]
            if b: break
        if not b: miss+=1; continue
        for x in b[:1]:
            for s in x.get('sections',[]):
                for w in s.get('readers',[]): k=w['display_name']; R[k][0]+=1; R[k][1]+=int(s.get('playtime') or 0); R[k][2].append((d['identifier'],s.get('section_number'),s.get('listen_url')))
        time.sleep(.3)
    out[lang]={k:v for k,v in R.items()}; print('==',lang,len(r['docs']),'books, not found',miss,'readers',len(R)); [print('  %-28s %4d parts %5d min'%(k,v[0],v[1]/60)) for k,v in sorted(R.items(),key=lambda x:-x[1][1])]
json.dump(out,open('lvreaders.json','w'))
