import json,math,os
S=__import__('os').path.expanduser('~/.cache/fsc-vctk/steer/'); A=__import__('os').path.expanduser('~/.local/share/fsc/models/supertonic-3/'); B=S+'mix/fsc/models/supertonic-3/'
N=['F1','F2','F3','F4','F5','M1','M2','M3','M4','M5']; G=json.load(open(S+'steer.json'))
V={n:json.load(open(A+n+'.json')) for n in N}
for slot,(g,w) in zip(N,G.items()):
    out=json.load(open(A+N[0]+'.json'))
    for k in('style_ttl','style_dp'):
        d=out[k]['data'][0]
        for r in range(len(d)):
            row=[sum(a*V[n][k]['data'][0][r][c] for a,n in zip(w,N)) for c in range(len(d[r]))]; l=math.hypot(*row); d[r]=[x/l for x in row]
    f=B+slot+'.json'; json.dump(out,open(f,'w')); s=os.stat(f); sha=open(A+slot+'.json.ok').read().split()[2]
    open(f+'.ok','w').write(f"{s.st_size} {int(s.st_mtime)} {sha}\n"); print(slot,g)
