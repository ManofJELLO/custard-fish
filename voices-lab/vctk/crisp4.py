from shape4_head import *
R={}
for n in('gb-f','gb-m2','ny-f-more','ny-m-more'):
    s,d=O[n]
    for k in(.6,1.): x=unit(s+k*QUS); print(n,k,flush=True); R[n,k]=(x,paced(x,d)); torch.save(R,'crisp4.pt')
for k in(.6,1.):
    os.makedirs(f'crisp/v{k}',exist_ok=True)
    for f,n in {'BritishWoman':'gb-f','BritishMan':'gb-m2','NewYorkWoman':'ny-f-more','NewYorkMan':'ny-m-more'}.items(): open(f'crisp/v{k}/{f}.f32','wb').write(np.concatenate([q.numpy().reshape(-1) for q in R[n,k]]).astype('<f4').tobytes())
