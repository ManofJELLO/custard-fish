# variants of a pair: crispness k and pace (length of the speech against F5's), from the search's own shares. CORPUS=canada wvary.py out.pt F:k.4 F:k.4:p1.12 M:first ...
import sys,os; AR=sys.argv[1:]
from wmake import *
FT=torch.load(HOME+'fits10.pt'); S=torch.load(HOME+os.environ.get('SRC','steady')+'.pt',weights_only=False); MD=torch.load(HOME+'made.pt',weights_only=False); FC_=faces(); FM=np.array(list(FC_.values())); f=HOME+AR[0]; OUT={}
for a in AR[1:]:
    g,*q=a.split(':')
    if 'first' in q: s,d=MD[g+' away']
    elif 'saved' in q: s,d=S[g] # as the search saved it, for a voice made with the firmness dial (its shares have one number more)
    else:
        ns=[n for n in FT if n[0]==g]; mean=sum(FT[n][0] for n in ns)/len(ns); c=S[g+' shares'].float(); dv=torch.stack([FT[n][0]-mean for n in ns]).reshape(len(ns),50,256); k=next((float(x[1:]) for x in q if x[0]=='k'),float(c[-1])); s=unit(unit(mean+torch.tensordot(c[:-1],dv,1)[None])+k*QUS); d=S[g][1]
        if len(q)==0: print('same as saved: %.1e'%(s-S[g][0]).abs().max())
    m=next((float(x[1:]) for x in q if x[0]=='m'),0.) # m.5: halfway from the searched voice to the first one
    if m: s=unit((1-m)*s+m*MD[g+' away'][0]); d=unit((1-m)*d+m*MD[g+' away'][1])
    p=next((float(x[1:]) for x in q if x[0]=='p'),None); d=paced(s,d,p) if p else d
    w=who(np.concatenate([x for sd in(1,7,8) for x in talk_(s,d,native(6),LANG_,seed=sd)+talk_(s,d,EN,seed=sd)])); print(C_NAME,a,'nearest person %.2f'%float((FM@w).max()),flush=True); OUT[a]=(s,d); torch.save(OUT,f)
