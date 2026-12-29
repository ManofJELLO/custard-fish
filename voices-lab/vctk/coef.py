# (PEOPLE=people) the mix behind each of the four voices as first made: how much of every direction
from ours import *; import pickle
O=torch.load('ours2.pt'); uk=[(way('north','us',j)+way('south','us',j))/2 for j in(0,1)]; yu=[way('ny','us',j) for j in(0,1)]; R={}; vo=LVoice(); from contour import T
def face(q):
    with torch.no_grad(): return who(np.concatenate([vo.audio(vo.latent([T[t]],q[0],vo.secs([T[t]],q[1]))[0])[0].cpu().numpy() for t in('011','018')]))
for n in('gb-f','gb-m2','ny-f-more','ny-m-more'):
    b=base(n[:4]); ax=uk if n[0]=='g' else yu; s=O[n][0].reshape(-1); B=torch.stack([b[0].reshape(-1),ax[0].reshape(-1)]+[d.reshape(-1) for d in dev[0]],1); lam=torch.full((B.shape[1],),.02); lam[0]=0
    x=torch.linalg.solve(B.T@B+torch.diag(lam),B.T@s); x=x/x[0]; again=unit((b[0]+x[1]*ax[0]+torch.tensordot(x[2:],dev[0],1))); print(n,'push %.2f, rest %.2f, rebuilt %.3f alike'%(x[1],float(x[2:].norm()),float((again*O[n][0]).sum(-1).mean())),flush=True); R[n]=(float(x[1]),x[2:].numpy(),face(O[n]))
pickle.dump((R,names_:=[s for g in G for s in G[g]]),open('coef.pkl','wb')); print(len(names_),'people',N,'directions')
