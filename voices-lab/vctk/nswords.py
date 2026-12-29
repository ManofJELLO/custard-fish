import sys,os; X=["The bus was full of young mothers and brothers, and some of them had lunch.","Come up and have some fun with us under the summer sun.","We ran past the grass path, had a bath, and laughed at the last glass.","After the class, half of the staff asked for a faster answer."]
if sys.argv[1]=='speak':
    from lean import *; from mix import *; import numpy as np
    J={s:L[s] for g in('north','south') for s in G[g]}; J.update({s:L[s] for s in G['ny']+G['us']}); J.update({n:style(n) for n in('F1','F5','M5')}); K=torch.load('list2.pt'); J.update({n:K[n] for n in K if 'avg-north' in n or 'avg-south' in n or n in('avg-us','avg-ny') or 'ns' in n})
    uk=avg(G['north']+G['south']); rng=np.random.default_rng(1)
    for h in range(6): # direction from half the people, on a neutral British average
        a=[*rng.permutation(F('north'))[:4],*rng.permutation(M('north'))[:2]]; b=[*rng.permutation(F('south'))[:4],*rng.permutation(M('south'))[:2]]; d=way0=sum(raw([s for s in a if sex[s]==q])-raw([s for s in b if sex[s]==q]) for q in 'FM')/2
        for k in(-3,3): J[f'half{h}{k:+}']=(add(uk[0],(k,d)),uk[1])
    J['avg-uk']=uk; torch.save(list(J),'names3.pt'); v=LVoice()
    with torch.no_grad():
        for n,(s,d) in J.items():
            for i,t in enumerate(X):
                for sd in(1,2):
                    f=f'said/{n}_w{i}_{sd}.npy'
                    if not os.path.exists(f): q=v.secs([t],d); l,_=v.latent([t],s,q,seed=sd); np.save(f,v.audio(l)[0].cpu().numpy()[:int(float(q)*44100)].astype(np.float16))
    print(len(J))
else:
    import numpy as np,torch; from phones import *; from ruler import force,G
    N=torch.load('names3.pt'); ld=lambda n,i,sd:logp(np.load(f'said/{n}_w{i}_{sd}.npy').astype(np.float64)); S=[[V[p] for p in read(ld('F1',i,1)).split()] for i in range(4)]
    for i in range(4): print('F1 reads:',' '.join(I[q] for q in S[i]))
    U=[V['ʌ']]; O=[V['ʊ']]; AE=[V['æ'],V['a']]; AH=[V['ɑː'],V['ɑ'] if 'ɑ' in V else V['ɑː']]; r={}
    def val(n,isn,tgt,oth):
        z=[]
        for i in isn:
            for sd in(1,2):
                lp=ld(n,i,sd); f=force(lp,S[i])
                for q,fr in zip(S[i],f):
                    if q in oth and fr: p=np.exp(lp[max(0,min(fr)-1):max(fr)+2]).mean(0); z.append(np.log10(p[tgt].sum()+1e-4)-np.log10(p[oth].sum()+1e-4))
        return float(np.mean(z)),len(z)
    for n in N: r[n]=(val(n,(0,1),O,U)[0],val(n,(2,3),AH,AE)[0])
    print('counted sounds',val('F1',(0,1),O,U)[1],val('F1',(2,3),AH,AE)[1])
    from itertools import combinations
    for j,l in enumerate(('"bus" as booss','"bath" as bahth')):
        a=np.array([r[s][j] for s in G['north'] if s in r]); b=np.array([r[s][j] for s in G['south'] if s in r]); u=np.array([r[s][j] for s in G['us'] if s in r]); z=np.concatenate([a,b]); rg=np.random.default_rng(0); nl=[(lambda p:p[:len(a)].mean()-p[len(a):].mean())(rg.permutation(z)) for _ in range(5000)]; print(l,'files: north %.2f south %.2f us %.2f | north-south chance p=%.3f'%(a.mean(),b.mean(),u.mean(),np.mean(np.abs(nl)>=abs(a.mean()-b.mean()))))
        print('   half-people direction: towards north',np.round([r[f'half{h}+3'][j] for h in range(6)],2),'towards south',np.round([r[f'half{h}-3'][j] for h in range(6)],2))
    for n in N:
        if n[0]!='p' and 'half' not in n: print(f'{n:18}','bus %.2f bath %.2f'%r[n],read(ld(n,2,1)))
