from core import *; import time
S=Say(); T=json.load(open('fast/texts.json'))
import torch.nn.functional as F
def pack(items):
    L=max(q['z'].shape[2] for q in items); n=max(q['m'].shape[2] for q in items); p=lambda t,k:F.pad(t,(0,k-t.shape[2]))
    return dict(emb=torch.cat([p(q['emb'],n) for q in items]),ttl=torch.cat([q['ttl'] for q in items]),m=torch.cat([p(q['m'],n) for q in items]),lm=torch.cat([p(q['lm'],L) for q in items]),z=torch.cat([p(q['z'],L) for q in items]))
def cu(q,x,t):
    B=x.shape[0]; y=S.v(noisy_latent=x,text_emb=q['emb'],style_ttl=q['ttl'],text_mask=q['m'],latent_mask=q['lm'],current_step=torch.full((B,),t,device=C),total_step=torch.ones(B,device=C)); return y[:B],y[B:]
if __name__=='__main__':
    its=[S.item('en',T['en'][i],v) for i,v in enumerate(['F5','M5','F1','M2','F3','M4','F2','M1'])]; its.sort(key=lambda q:q['z'].shape[2])
    with torch.no_grad():
        for B in(1,4,8):
            k=its[-B:]; q=pack(k); c,u=cu(q,q['z'],.3); c1,u1=cu(pack(k[:1]),k[0]['z'],.3); L=k[0]['z'].shape[2]; t0=time.time()
            for _ in range(10): c,u=cu(q,q['z'],.3); 
            float(c.sum()); print(B,'at once',round((time.time()-t0)/10/B*1e3,1),'ms each; padding changes it by',float((c[:1,:,:L]-c1).abs().max()),flush=True)
