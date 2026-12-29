# how alike people are to the speaker recogniser: each person's own clips, and real people to each other
import numpy as np,glob,os,pickle; from hear import who; from t_clean import cl as clip; from mix import G,sex,L
ks=['001','003','005','007','008','011','014','016','018','019','021','024']; E={}
for s in L:
    e=[who(clip(f'{s}_{t}').numpy()) for t in ks if os.path.exists(f'clean/{s}_{t}.wav')]; E[s]=np.array(e)
C={s:e.mean(0)/np.linalg.norm(e.mean(0)) for s,e in E.items()}; pickle.dump(C,open('faces2.pkl','wb'))
own=[float((E[s][i]@(lambda q:q/np.linalg.norm(q))(np.delete(E[s],i,0).mean(0)))) for s in E for i in range(len(E[s]))]
print('one clip against the rest of the same person: 5%% %.2f median %.2f'%(np.percentile(own,5),np.median(own)))
nn={s:max((float(C[s]@C[q]),q) for q in C if q!=s) for s in C}; v=[x[0] for x in nn.values()]; print('real person to the most similar OTHER person: median %.2f, 90%% %.2f, most %.2f'%(np.median(v),np.percentile(v,90),max(v)))
one=[max(float(E[s][i]@C[q]) for q in C if q!=s) for s in E for i in range(len(E[s]))]; print('one clip to the most similar other person: median %.2f, 90%% %.2f'%(np.median(one),np.percentile(one,90)))
