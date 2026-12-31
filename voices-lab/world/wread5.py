# "reed" for the present tense: the same 40 takes
from wmake import *; from phones import *; import glob,collections; L=W0+'listen/read40/'; [os.remove(f) for f in glob.glob(L+'*.pcm')+glob.glob(L+'whisper-*.txt')]
g=lambda f:torch.load(HOME+f,weights_only=False); O4=torch.load('ours4.pt'); N=torch.load(W0+'nigeria/made.pt')
V_={'M5':style('M5'),'F5':style('F5'),'british man':O4['gb-m2'],'us man':O4['ny-m-more'],'us woman':O4['ny-f-more'],'nigerian man':N['M away'],'nigerian woman':N['F away'],'latin man (strict)':g('steady-b.pt')['M'],'latin woman':g('steady.pt')['F']}; info={}
i=0
for n,x in V_.items():
    for t in("May I read a file?","May I reed a file?"):
        c=collections.Counter()
        for sd in range(1,31):
            a=talk_(*x,[t],seed=sd)[0]; b=np.concatenate([np.zeros(8000),resample_poly(a/np.abs(a).max()*.6,160,441),np.zeros(16000)]); (b*32767).astype('<i2').tofile(L+f'{i}-{sd:02d}.pcm')
            if sd<9: q=read(logp(np.pad(a,4000))).split(); j=[k for k,z in enumerate(q) if z=='ɹ']; c[q[j[-1]+1] if j and j[-1]+1<len(q) else '-']+=1
        info[i]=(n+' '+t.split()[2]+' '+' '.join(f'{k}{v}' for k,v in c.most_common(4)),0,0,0); i+=1
json.dump(info,open(L+'info.json','w'))
