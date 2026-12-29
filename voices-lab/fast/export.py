import torch,sys,struct,numpy as np,math; sys.path.insert(0,__import__('os').path.expanduser('~/.cache/fsc-vctk')); from net import Net
d=torch.load(sys.argv[1],weights_only=False,map_location='cpu'); st,names,k,rank=d['state'],d['names'],d['k'],d['rank']; n=Net('vector_estimator')
u=np.linspace(0,1,33); at=(u-.4*(np.cos(np.pi/2*u)-1+u))[::32//k]; o=b'FSC1'+struct.pack('<I',k)+at.astype('<f4').tobytes(); W=[]; lost=0
for w,q in names.items():
    s=n.w[w].shape
    if f'A.{q}' in st: a,b=st[f'A.{q}'].float(),st[f'B.{q}'].float()/(.02*math.sqrt(st[f'A.{q}'].shape[1])); r=a.shape[1]; t=[a,b]; R,Cc=s[0],s[1]
    else: t=[st[f'D.{q}'].float()]; r=0; R,Cc=1,t[0].numel()
    # both sides of a like size, so 16 bits do
    if r: z=(b.abs().max()/a.abs().max()).sqrt().clamp(min=1e-4); t=[a*z,b/z]
    x=torch.cat([v.reshape(-1) for v in t]).numpy(); h=x.astype('<f2'); assert np.isfinite(h).all(); lost=max(lost,float(np.abs(h-x).max()/max(np.abs(x).max(),1e-9))); e=w.encode(); W.append(struct.pack('<I',len(e))+e+struct.pack('<III',R,Cc,r)+h.tobytes())
o+=struct.pack('<I',len(W))+b''.join(W); open(sys.argv[2],'wb').write(o); print(len(W),'weights',round(len(o)/1e6,1),'MB, rounding',lost,'steps at',at.round(3))
