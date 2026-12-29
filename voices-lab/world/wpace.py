from wmake import *; import wsay_text as W_
M=torch.load(HOME+'made.pt'); L=W0+'listen/pace/'; os.makedirs(L,exist_ok=True); T_={}
def tk(s,d,t,lang,sp,seed):
    LNG[0]=lang
    with torch.no_grad(): q=v.secs([t],d); q=(q-.5)*sp+.5; return v.audio(v.latent([t],s,q,seed=seed)[0])[0].cpu().numpy()[:int(float(q)*44100)]
if __name__=='__main__':
    for g in 'FM':
        for tag,(s,d),sp in(('now',M[g+' away'],1.),('slower12',M[g+' away'],1.12),('slower25',M[g+' away'],1.25),('average',M[g],1.)):
            for lg in('fr','en'):
                for i,t in enumerate(W_.SAY[lg]+W_.EX.get(lg,[])):
                    k=f'{g}-{tag}_fr_{lg}_{i}'; sf.write(L+k+'.wav',resample_poly(tk(s,d,t,lg,sp,1),160,441)*3,16000); T_[k]=t
    json.dump(T_,open(L+'t.json','w'),ensure_ascii=False)
