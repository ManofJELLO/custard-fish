# accent ruler on real people: the recogniser's probabilities at each sound of each sentence, person by person, tested on people it hasn't seen
import sys,pickle,os,re,numpy as np
from phones import *; from contour import T,G,m as META; from enc import clip
G={k:v.split() for k,v in G.items()}; ts=sorted(T); sex={k.split('_')[0]:v[3] for k,v in META.items()}
IPA=[i for i in range(len(I)) if I[i] not in('<pad>','<s>','</s>','<unk>','|')]
def force(lp,seq): # frames of each sound in seq (Viterbi, blanks between)
    s=[0]; [s.extend((q,0)) for q in seq]; blank=V['<pad>']; s=[blank if i%2==0 else q for i,q in enumerate(s)]; n,k=len(lp),len(s); D=np.full((n,k),-1e9); B=np.zeros((n,k),np.int8); e=lp[:,s]; D[0,:2]=e[0,:2]
    for t in range(1,n):
        a=D[t-1]; b=np.concatenate([[-1e9],a[:-1]]); c=np.concatenate([[-1e9]*2,a[:-2]]); c=np.where([(i%2==1 and i>1 and s[i]!=s[i-2]) for i in range(k)],c,-1e9); q=np.stack([a,b,c]); B[t]=q.argmax(0); D[t]=q.max(0)+e[t]
    j=k-1 if D[-1,-1]>D[-1,-2] else k-2; r=[[] for _ in seq]
    for t in range(n-1,-1,-1):
        if j%2: r[j//2].append(t)
        j-=int(B[t,j])
    return r
def common(t): # the sentence's sounds as F5 is read
    import soundfile as sf; return [V[p] for p in read(logp(sf.read(f'ref/{t}.wav')[0])).split()]
SEQ={t:common(t) for t in ts}
def feat(a,t,sr=44100): # sounds x probabilities (blank left out)
    lp=logp(a,sr); r=force(lp,SEQ[t]); p=np.exp(lp[:,IPA]); p=p/p.sum(1,keepdims=True); return np.array([np.log(p[max(0,min(f)-1):max(f)+2].mean(0)+1e-3) if f else np.full(len(IPA),np.nan) for f in r])
if __name__=='__main__':
    X={}
    for k in sorted(META):
        s,t=k.split('_')
        if META[k][0].split('She is given')[0].replace(' ,',',')!=T[t]: continue
        X[(s,t)]=feat(clip(k).numpy(),t)
    pickle.dump((X,SEQ),open('phon.pkl','wb')); print(len(X))
