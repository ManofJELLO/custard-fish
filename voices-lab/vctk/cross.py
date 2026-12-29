import sys; W=sys.argv[1]; F_=sys.argv[2:]; src=open('fit.py').read().split("TR=[t for t")[0]; sys.argv=['x',W,'F5','1','8']; exec(src)
import glob
al=ts
for f in F_:
    s=torch.load(f); print(f'measured towards {W}: {f:28} seen %.2f r=%.2f'%judge(s,[t for t in ts if t not in TEST]),'unseen %.2f r=%.2f'%judge(s,TEST),flush=True)
