# each woman: her recordings and her own fitted voice, how firm
import wsteady; wsteady.SD_=(7,8)
from wsteady import *
from firm import firm
import soundfile as sf,corpus
FT=torch.load(HOME+'fits10.pt'); d=M['F away'][1]; G_=os.environ.get('ONLY','F')
for n in [n for n in FT if n[0] in G_]:
    R=[sf.read(corpus.PATH(k))[0] for k,_ in corpus.PEOPLE[n][:25]]; R=[r if r.ndim==1 else r.mean(1) for r in R]; A=[a for l,t in((LANG_,T_es[:4]),('en',T_en[:3])) for a in talk_(FT[n][0],d,t,l,seed=7)]
    print('%-26s recorded %.1f dB %.0f%% | fitted %.1f dB %.0f%% | mos %.2f %.2f'%(n,*firm(R),*firm(A),*mos(A)),flush=True)
