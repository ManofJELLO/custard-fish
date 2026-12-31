# the crispness direction (QUS) worked back from the blends, now that single people's files are gone:
# made.pt holds s0=b, s6=unit(b+.6Q), s1=unit(b+Q) with b of length 1, so a*s6-.6c*s1=.4*s0 and Q=c*s1-s0
import torch,os
W=os.path.expanduser('~/.cache/fsc-world/'); V=os.path.expanduser('~/.cache/fsc-vctk/'); un=lambda x:x/x.norm(dim=-1,keepdim=True); R={}
for c in('nigeria','spanish','korea','egypt'):
    m=torch.load(W+c+'/made.pt',weights_only=False,map_location='cpu')
    for g in 'FM':
        s0,s6,s1=(m[g+k][0].double().reshape(50,256) for k in('+0','+0.6','+1.0')); Q=torch.zeros(50,256,dtype=torch.double); left=0
        for i in range(50):
            A=torch.stack([s6[i],-.6*s1[i]],1); x=torch.linalg.lstsq(A,.4*s0[i][:,None]).solution[:,0]; left=max(left,float((A@x-.4*s0[i]).norm())); Q[i]=x[1]*s1[i]-s0[i]
        R[c,g]=Q; print(c,g,'size %.4f, equation left over %.1e'%(Q.norm(dim=-1).mean(),left))
k=list(R); [print(a,b,'differ by %.2e of its size'%((R[a]-R[b]).norm()/R[a].norm())) for a,b in((k[0],k[1]),(k[0],k[2]),(k[0],k[3]),(k[0],k[4]),(k[0],k[6]))]
Q=sum(R[x] for x in k[:4])/4
for c in('nigeria','spanish'):
    m=torch.load(W+c+'/made.pt',weights_only=False,map_location='cpu')
    for g in 'FM':
        for s in('0.6','1.0'): print(c,g,s,'remade from it, largest difference %.1e'%(un(m[g+'+0'][0].double().reshape(50,256)+float(s)*Q)-m[g+'+'+s][0].reshape(50,256)).abs().max())
torch.save(Q.float()[None],V+'qus.pt')
