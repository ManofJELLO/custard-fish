from t_clean import *
who_=os.environ.get('WHO','').split() or (G['north']+' '+G['us']+' '+G['ny']+' '+G['south']).split()
for s in who_:
    if os.path.exists(f'people2/{s}.pt') or not any(os.path.exists(f'clean/{s}_{t}.wav') for t in ts): continue
    dat={}; dur={}
    for t in ts:
        if not os.path.exists(f'clean/{s}_{t}.wav') or META[f'{s}_{t}'][0].split('She is given')[0].replace(' ,',',')!=T[t]: continue
        a=cl(f'{s}_{t}'); dat[t]=F_.data(None,a); dur[t]=len(a)/44100
    p=F_.fit(dat,steps=300,lr=.01,pull=.03,say=s); d=F_.fit_d(dur,steps=120); torch.save((p,d),f'people2/{s}.pt')
