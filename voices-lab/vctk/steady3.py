# short phrases, six takes each: how often a voice adds or loses two or more sounds against what it usually says
import collections,sys; from lean import *; from phones import read,logp
X=["Sorry.","May I run a command?","May I edit a file?","May I write a file?","May I delete a file?","May I read a file?","May I search the web?","May I open a web page?","May I search your files?","May I think it through?","Hello, this is how I sound.","The code is on screen.","Okay.","One moment.","Yes.","It's half past nine."]
def ed(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a):
        p,d[0]=d[0],i+1
        for j,y in enumerate(b): p,d[j+1]=d[j+1],min(d[j+1]+1,d[j]+1,p+(x!=y))
    return d[-1]
J={k:x for k,x in torch.load(sys.argv[1]).items() if not k.startswith('avg')}; v=LVoice(); r={}
with torch.no_grad():
    for n,(s,d) in J.items():
        for t in X:
            q=v.secs([t],d); r[(n,t)]=[tuple(read(logp(np.pad(v.audio(v.latent([t],s,q,seed=sd)[0])[0].cpu().numpy()[:int(float(q)*44100)],4000))).split()) for sd in range(40,46)]
for n in J:
    bad=[]
    for t in X: ref=collections.Counter(sum((r[(m,t)] for m in J),[])).most_common(1)[0][0]; bad+=[(t,' '.join(x)) for x in r[(n,t)] if ed(ref,x)>=(2 if len(ref)<8 else 3)]
    print(f'{n:14} off in {len(bad)} of {6*len(X)}',bad[:4],flush=True)
