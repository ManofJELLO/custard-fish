from lean import *; import soundfile as sf,os
J=torch.load('ours3.pt'); v=LVoice(); P="Good morning. Your first meeting is at half past nine, and the weather should stay dry until the afternoon. I asked about the coffee, and my daughter will talk to the last person in the office before we order more."
os.makedirs("samples/clean",exist_ok=True); D=os.path.expanduser('~/fsc-supertonic/crates/fsc-audio/voices/'); os.makedirs(D,exist_ok=True)
for n,k in {'BritishWoman':'gb-f','BritishMan':'gb-m2','NewYorkWoman':'ny-f-more','NewYorkMan':'ny-m-more'}.items(): s,d=J[k]; s=s/s.norm(dim=-1,keepdim=True); d=d/d.norm(dim=-1,keepdim=True); open(D+n+'.f32','wb').write(np.concatenate([s.numpy().reshape(-1),d.numpy().reshape(-1)]).astype('<f4').tobytes())
with torch.no_grad():
    for o,k in {'1-British-woman':'gb-f','2-British-man':'gb-m2','3-New-York-New-Jersey-woman':'ny-f-more','4-New-York-New-Jersey-man':'ny-m-more'}.items():
        s,d=J[k]; q=v.secs([P],d); l,_=v.latent([P],s,q,seed=1); sf.write(f'samples/clean/{o}.wav',np.tanh(v.audio(l)[0].cpu().numpy()[:int(float(q)*44100)]*2.2),44100,subtype='PCM_16'); print(o,round(float(q),1),'s')
