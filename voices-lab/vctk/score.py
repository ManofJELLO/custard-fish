# does a voice file speak with the accent? sentences it was never fitted on, scored against real people (leaving out the person it came from)
import pickle,numpy as np,torch,os,sys
from ruler import feat,G,ts,sex,T; import ruler,json
X,SEQ=pickle.load(open('phon.pkl','rb')); TEST=['002','006','010','013','015','017','020']; nf=next(iter(X.values())).shape[1]
def row(D,s): return np.concatenate([(D[(s,t)] if (s,t) in D else np.full((len(SEQ[t]),nf),np.nan)) for t in TEST]).reshape(-1)
def axis(a,b,drop=()):
    A=np.array([row(X,s) for s in a if s not in drop]); B=np.array([row(X,s) for s in b if s not in drop]); mu=np.nanmean(np.vstack([A,B]),0); A=np.where(np.isnan(A),mu,A); B=np.where(np.isnan(B),mu,B); d=A.mean(0)-B.mean(0); sd=np.sqrt((A.var(0)*len(A)+B.var(0)*len(B))/(len(A)+len(B)))+.3; w=d/sd**2; w[np.abs(d/sd)<.6]=0; w[np.isnan(w)]=0; c=(A.mean(0)+B.mean(0))/2; k=d@w
    return lambda x:float((np.where(np.isnan(x),mu,x)-c)@w/k)
AX={"N-US":("north","us"),"S-US":("south","us"),"NY-US":("ny","us")}
def scores(x,drop=()): return {n:round(axis(G[a],G[b],drop)(x),2) for n,(a,b) in AX.items()}
def heard(n): return np.nanmean([np.concatenate([feat(np.load(f'said/{n}_{t}_{sd}.npy').astype(np.float64),t) for t in TEST]).reshape(-1) for sd in(1,2)],0)
