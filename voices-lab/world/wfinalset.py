# the chosen versions of a pair as final.pt: CORPUS=canada wfinalset.py F=vary2.pt:F:first:p1.2 M=vary2.pt:M:p1.15
import sys,os,torch; H=os.path.expanduser('~/.cache/fsc-world/')+os.environ['CORPUS']+'/'; O={}
for a in sys.argv[1:]: g,q=a.split('=',1); f,k=q.split(':',1); O[g]=torch.load(H+f,weights_only=False)[k]
torch.save(O,H+'final.pt'); print(os.environ['CORPUS'],list(O))
