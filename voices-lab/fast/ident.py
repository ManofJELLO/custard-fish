# does the quick way blur voices together? likeness (CAM++, as the app's) within and between voices, both ways
from distil import *; import hear,warnings; warnings.simplefilter('ignore')
S=Say(); T=json.load(open('fast/texts.json')); N=['F1','F2','F3','F4','F5','M1','M2','M3','M4','M5','BritishWoman','BritishMan','NewYorkWoman','NewYorkMan']; TX=[T['en'][i] for i in(1,2,3,4,5,9)]+["Custard fish, what time is it?","Custard fish, play some music in the kitchen."]
d=torch.load('fast/s4b.pt',weights_only=False); st=Student(d['rank']); st.load_state_dict(d['state']); st.put()
def old(q,n=8):
    x=q['z']
    for k in range(n): c,u=S.cu(q,x,k/n); x=x+(4*c-3*u)/n
    return x
E={w:np.zeros((len(N),len(TX),192)) for w in('old','new','ref')}
with torch.no_grad():
    for a,v in enumerate(N):
        for b,x in enumerate(TX):
            q=S.item('en',x,v,seed=700+a*20+b)
            for w,f in(('old',old),('new',lambda q:st.run(q,q['z'],G32[::2])),('ref',lambda q:old(q,32))): E[w][a,b]=hear.who(S.sound(f(q)).cpu().numpy())
np.save('fast/ident.npy',E)
P=[(i,j) for i in range(len(N)) for j in range(len(N)) if i!=j]; pr={w:E[w].mean(1)/np.linalg.norm(E[w].mean(1),axis=1,keepdims=True) for w in E}
for w in E:
    same=[E[w][i,k]@(lambda m:m/np.linalg.norm(m))(np.delete(E[w][i],k,0).mean(0)) for i in range(len(N)) for k in range(len(TX))]; diff=np.array([[E[w][j,k]@pr[w][i] for k in range(len(TX))] for i,j in P]); ss=[(E[w][j,k]@pr[w][i]) for i,j in P for k in range(len(TX)) if (N[i][0]==N[j][0]) and i<10 and j<10]
    print(f'{w}: same voice {np.mean(same):.3f} (least {np.min(same):.2f}) | other voices {diff.mean():.3f}, same sex {np.mean(ss):.3f}, over 0.30 {100*(diff>=.3).mean():.1f}% | M1 like M5: {np.round([E[w][5,k]@pr[w][9] for k in range(len(TX))],2)}',flush=True)
o=[E['new'][i,k]@pr['ref'][i] for i in range(len(N)) for k in range(len(TX))]; p=[E['old'][i,k]@pr['ref'][i] for i in range(len(N)) for k in range(len(TX))]; print(f'like its own voice at 32 passes: today {np.mean(p):.3f}, quick {np.mean(o):.3f}'); D_=np.array([E['new'][j]@pr['ref'][i]-E['old'][j]@pr['ref'][i] for i,j in P]).mean(1); r=np.random.default_rng(0); b=[r.choice(D_,len(D_)).mean() for _ in range(2000)]; print(f'quick makes others alike by {D_.mean():+.3f} (95%: {np.percentile(b,2.5):+.3f} to {np.percentile(b,97.5):+.3f})')
