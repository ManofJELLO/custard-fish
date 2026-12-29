# speak.py list.pt: {name: (ttl, dp)} -> said/<name>_<sentence>_<seed>.npy for the unseen sentences
import sys; from lean import *; from contour import T
TEST=['002','006','010','013','015','017','020']; v=LVoice(); J=torch.load(sys.argv[1]); import os
with torch.no_grad():
    for n,(s,d) in J.items():
        for t in TEST:
            for sd in(1,2):
                f=f'said/{n}_{t}_{sd}.npy'
                if os.path.exists(f): continue
                q=v.secs([T[t]],d); l,_=v.latent([T[t]],s,q,seed=sd); np.save(f,v.audio(l)[0].cpu().numpy()[:int(float(q)*44100)].astype(np.float16))
    print('spoken',len(J))
