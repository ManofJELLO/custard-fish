from probe import *
if __name__=='__main__':
    rng=np.random.default_rng(3); W=[np.eye(10)[i] for i in range(10)]
    while len(W)<230:
        w=rng.dirichlet(np.full(10,.35)); 
        if rng.random()<.5: w=1.3*w-.3*rng.dirichlet(np.full(10,.35))
        W.append(w)
    W=np.array(W); f,m=V['F5'],V['M5']; rows=[]
    for r in range(50):
        t=f[0].copy(); t[0,r]=m[0][0,r]; rows.append((t,f[1]))
    with Pool(6,init) as p: Y=np.array(p.map(job,[mix(w) for w in W]+rows+[(m[0],f[1]),(f[0],m[1])],chunksize=4))
    np.savez(S+'exp.npz',W=W,Y=Y)
    print(M); 
    for n,y in zip(N,Y): print(n,np.round(y,2), '%.0f Hz'%(100*2**(y[0]/12)))
    R=Y[230:280]-Y[4]; full=Y[280]-Y[4]; print('F5 -> M5, all 50 rows:',np.round(full,2),' only the timing part:',np.round(Y[281]-Y[4],2)); print('sum of the rows one at a time',np.round(R.sum(0),2))
    for k in (0,2): o=np.argsort(-abs(R[:,k]))[:8]; print(M[k],[(int(i),round(float(R[i,k]),2)) for i in o])
    X=W[:230]-W[:230].mean(0); 
    tr=np.r_[0:10,30:230]; te=np.r_[10:30]
    def feats(w): return np.c_[np.ones(len(w)),w]
    for k in range(5):
        A_=feats(W[tr]); c=np.linalg.solve(A_.T@A_+.05*np.eye(11),A_.T@Y[tr,k]); e=feats(W[te])@c-Y[te,k]
        print(f'{M[k]:32} spread {Y[te,k].std():.2f}  error {np.sqrt((e**2).mean()):.2f}  explained {1-(e**2).mean()/Y[te,k].var():.0%}')
