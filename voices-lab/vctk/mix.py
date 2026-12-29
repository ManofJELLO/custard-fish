import torch,os,json; P_=os.environ.get('PEOPLE','people'); from net import style; from contour import G,m
G={k:[s for s in v.split() if os.path.exists(f'{P_}/{s}.pt')] for k,v in G.items()}; sex={k.split('_')[0]:v[3] for k,v in m.items()}; L={s:torch.load(f'{P_}/{s}.pt') for g in G.values() for s in g}
unit=lambda s:s/s.norm(dim=-1,keepdim=True)
raw=lambda ss,j=0:sum(L[s][j] for s in ss)/len(ss)
avg=lambda ss:(unit(raw(ss)),unit(raw(ss,1)))
F=lambda g:[s for s in G[g] if sex[s]=='F']; M=lambda g:[s for s in G[g] if sex[s]=='M']
def way(a,b,j=0): # from group b to group a, women and men worked out apart so the sexes' share can't leak in
    r=[raw(f(a),j)-raw(f(b),j) for f in(F,M) if f(a) and f(b)]; return sum(r)/len(r)
add=lambda s,*w:unit(s+sum(k*d for k,d in w))
if __name__=='__main__':
    print({g:(len(F(g)),len(M(g))) for g in G}); ns=way('north','south'); nu=way('north','us'); su=way('south','us'); yu=way('ny','us'); f5,m5,f1=style('F5'),style('M5'),style('F1'); J={}
    print('size of each difference',{n:round(float(d.norm(dim=-1).mean()),3) for n,d in(('N-S',ns),('N-US',nu),('S-US',su),('NY-US',yu))}); n=lambda a,b:float((a*b).sum()/a.norm()/b.norm()); print('N-US and S-US point the same way:',round(n(nu,su),2),' N-S and NY-US:',round(n(ns,yu),2))
    for g in G: J['avg-'+g]=avg(G[g])
    for g in('north','us','south'): J[f'avg-{g}-F']=avg(F(g)); J[f'avg-{g}-M']=avg(M(g))
    J['avg-ny-F']=avg(F('ny')); b=J['avg-north-F']
    for k in(1,2,3): J[f'avg-north-F+{k}ns']=(add(b[0],(k,ns)),b[1])
    for k in(1,2,3): J[f'F5+{k}ns']=(add(f5[0],(k,ns)),f5[1])
    for k in(1,2): J[f'F5-{k}nu']=(add(f5[0],(-k,nu)),f5[1]); J[f'F1+{k}nu']=(add(f1[0],(k,nu)),f1[1]); J[f'avg-north-F+{k}nu']=(add(b[0],(k,nu)),b[1])
    b=J['avg-ny-F']
    for k in(1,2,3): J[f'avg-ny-F+{k}yu']=(add(b[0],(k,yu)),b[1])
    torch.save(J,'list2.pt'); print(len(J))
