# voices as the app keeps them: wpack.py FOLDER, then Name=file.pt:key ...
import sys,os,torch,numpy as np
W0=os.path.expanduser('~/.cache/fsc-world/'); unit=lambda x:x/x.norm(dim=-1,keepdim=True)
for a in sys.argv[2:]:
    n,q=a.split('='); f,k=q.split(':',1); s,d=torch.load(W0+f,weights_only=False)[k]; assert s.numel()==12800 and d.numel()==128,(s.shape,d.shape)
    b=np.concatenate([unit(s.reshape(50,256).float()).numpy().reshape(-1),unit(d.reshape(8,16).float()).numpy().reshape(-1)]).astype('<f4').tobytes(); open(os.path.join(sys.argv[1],n+'.f32'),'wb').write(b); print(n,len(b),'moved by normalising %.4f'%float((unit(s)-s).abs().max()))
