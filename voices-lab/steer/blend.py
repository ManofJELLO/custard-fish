import json,math
S=__import__('os').path.expanduser('~/.cache/fsc-vctk/steer/')
A=__import__('os').path.expanduser('~/.local/share/fsc/models/supertonic-3/'); B=S+'mix/fsc/models/supertonic-3/'
load=lambda n:json.load(open(A+n+'.json'))
def mix(parts):
    """parts: {voice: weight}; weights add up to 1, and may be over 1 or below 0"""
    vs={n:load(n) for n in parts}; out=load(next(iter(parts)))
    for k in ('style_ttl','style_dp'):
        d=out[k]['data'][0]
        for r in range(len(d)):
            row=[sum(w*vs[n][k]['data'][0][r][c] for n,w in parts.items()) for c in range(len(d[r]))]
            l=math.hypot(*row); d[r]=[x/l for x in row]
    return out
# slot file -> recipe
R={'F1':{'F5':.5,'M5':.5},'F2':{'F5':.75,'M5':.25},'F3':{'F5':.25,'M5':.75},'F4':{'F5':.5,'F1':.5},'F5':{'F5':.5,'F3':.5},
   'M1':{'M5':.5,'M1':.5},'M2':{'M5':.5,'M3':.5},'M3':{'F5':1.4,'F1':-.4},'M4':{'M5':1.4,'M1':-.4},'M5':{'F5':.34,'F2':.33,'F4':.33}}
for slot,r in R.items(): json.dump(mix(r),open(B+slot+'.json','w'))
