import sys,os; A="The bus was full of young mothers and brothers, and some of them had lunch."
B={'plain':A,'oo':"The booss was full of yoong mootherz and broothers, and soom of them had loonch.".replace('mootherz','moothers'),'ou':"The bouss was full of young mouthers and brouthers, and soum of them had lounch.",'u':"The buss was full of yung muthers and bruthers, and sum of them had lunch.",'uh':"The bush's was full".replace("bush's","bůs")+" of yung mŭthers and brŭthers, and sŭm of them had lŭnch.",'oe':"The buus was full of yuung muuthers and bruuthers, and suum of them had luunch."}
VO=['avg-north','avg-north-M','avg-north-F+1ns','F5','F1']
if sys.argv[1]=='speak':
    from lean import *; K=torch.load('list2.pt'); v=LVoice()
    with torch.no_grad():
        for n in VO:
            s,d=K[n] if n in K else style(n); q=v.secs([A],d)
            for k,t in B.items():
                try:
                    for sd in(1,2): l,_=v.latent([t],s,q,seed=sd); np.save(f'said/combo_{n}_{k}_{sd}.npy',v.audio(l)[0].cpu().numpy()[:int(float(q)*44100)].astype(np.float16))
                except KeyError as e: print(k,'has a letter it does not know',e); break
        P="I was coming home on the bus last night, and I had a nice cup of coffee and some butter pie. It's much better than the one my mother used to make."; Q=P.replace('bus','booss').replace('cup','coop').replace('some','soom').replace('butter','bootter').replace('much','mooch').replace('mother','moother')
        import soundfile as sf
        for o,n,t in(('1-F5-original','F5',P),('2-F5-turned-American','F5-2nu',P),('3-average-Northern-all-12','avg-north',P),('4-average-Northern-7-women','avg-north-F',P),('5-average-Northern-5-men','avg-north-M',P),('6-average-Northern-men-with-respelling','avg-north-M',Q),('7-average-American-17','avg-us',P),('8-average-New-York-New-Jersey-4','avg-ny',P)):
            s,d=K[n] if n in K else style(n); q=v.secs([P],d); l,_=v.latent([t],s,q,seed=1); a=v.audio(l)[0].cpu().numpy()[:int(float(q)*44100)]; sf.write(f'samples/{o}.wav',np.tanh(a*2.2),44100,subtype='PCM_16')
else:
    import numpy as np,glob; from phones import *; from ruler import force
    ld=lambda n,k,sd:logp(np.load(f'said/combo_{n}_{k}_{sd}.npy').astype(np.float64))
    for n in VO:
        S=[V[p] for p in 'ð ə b ʌ s w ʌ z f ʊ l ʌ v j ʌ ŋ m ʌ ð ɚ z æ n d b ɹ ʌ ð ɚ z æ n d s ʌ m ʌ v ð ɛ m h æ d l ʌ n tʃ'.split()]
        for k in B:
            if not os.path.exists(f'said/combo_{n}_{k}_1.npy'): continue
            z=[]
            for sd in(1,2):
                lp=ld(n,k,sd); f=force(lp,S)
                for i,(q,fr) in enumerate(zip(S,f)):
                    if q==V['ʌ'] and i in(3,14,17,24,32,42) and fr: p=np.exp(lp[max(0,min(fr)-1):max(fr)+2]).mean(0); z.append([p[V[x]]/p[[V[y] for y in('ʌ','ʊ','uː','ə','ɑː','ɔ','aʊ','oʊ')]].sum() for x in('ʊ','uː','ʌ')])
            print(f'{n:16} {k:6} ʊ %.2f uː %.2f ʌ %.2f'%tuple(np.mean(z,0)),read(ld(n,k,1)))
