# CORPUS=... wcheck.py: the searched voices (steady.pt) beside the first ones, on takes the search never saw; how alike the group's own people are; and samples to hear
import wsteady; wsteady.SD_=(7,8,9)
from wsteady import *
FC_=faces(); nm=list(FC_); FM=np.array([FC_[n] for n in nm]); REFV=[style('F5'),style('M5'),O4['gb-f'],O4['gb-m2']]; ref=np.mean([courses(*x)[0].mean(0) for x in REFV],0); nes=len(T_es); SRC=os.environ.get('SRC','steady'); S=torch.load(HOME+SRC+'.pt',weights_only=False)
GS=os.environ.get('ONLY','FM')
for g in GS: i=[k for k,n in enumerate(nm) if n[0]==g]; Z=FM[i]@FM[i].T; q=np.sort(Z[np.triu_indices(len(i),1)]); print(C_NAME,g,len(i),'people; the most alike two of them %.2f, next %.2f, usual %.2f'%(q[-1],q[-2],np.median(q)))
for n,x in [('F5',REFV[0]),('app British man',REFV[3])]+[(f'{g} {k}',v_) for g in GS for k,v_ in(('first',M[g+' away']),(SRC,S[g]))]:
    c,L,A=courses(*x); e=c-ref[None]; u=lambda a,b:float(np.sqrt((e[:,a:b]**2).mean())); w=who(np.concatenate(A)); a=np.concatenate([y/np.sqrt((y**2).mean()+1e-12)*.06 for y in A]); d_=FM@w
    print('%-16s wavers own %.1f en %.1f | swell, worst of 20 %.1f dB | sharp %.1f esses %.0f pauses %.0f%% speech %.2f background %.2f | pitch %.0f | nearest %.2f (%s), ready voice %.2f'%(n,u(0,nes),u(nes,None),np.percentile(c[:,:,2]-c[:,:,0],95),float(np.mean(sharp(a))),esses(A),streak(A)[1],*mos(A),pitch(a)[0],d_.max(),nm[int(d_.argmax())],float((preset@w).max())),flush=True)
Z=lambda s:np.zeros(int(44100*s)); B=np.sin(np.arange(4410)*2*np.pi*660/44100)*np.hanning(4410)*.05; o=[]; tx=([] if LANG_=='en' else [(t,LANG_) for t in W_.SAY[LANG_]])+[(t,'en') for t in (EN if LANG_=='en' else EN[1:3])+["May I reed a file?"]]
for k,g in enumerate(GS,1):
    A=[talk_(*S[g],[t],l)[0] for t,l in tx]; q=np.concatenate(A); gain=.1/np.sqrt((q[np.abs(q)>.01]**2).mean()); o+=[x_ for _ in range(k) for x_ in(B,Z(.12))]+[Z(.3)]+[y for a in A for y in(a*gain,Z(.35))]+[Z(.5)]
y=np.concatenate(o); y*=min(1,.97/abs(y).max()); sf.write(W0+f'listen/{C_NAME}{"-"+SRC if SRC!="steady" else ""}.wav',y,44100,subtype='PCM_16'); print('sample',round(len(y)/44100),'s')
