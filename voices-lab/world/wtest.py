# the tools without single people's files: do they remake a voice as saved?
from wmake import *
m=torch.load(W0+'nigeria/made.pt',weights_only=False); s=unit(m['F+0'][0]+.6*QUS); print('sound: largest difference %.1e'%(s-m['F'][0]).abs().max()); d=paced(s,m['F+0'][1]); print('timing: largest difference %.1e'%(d-m['F'][1]).abs().max())
import person; print('person.py loads; crisp size %.4f'%QUS.norm(dim=-1).mean())
