# how the students differ from today's in ways a distance can't say: pitch and its range, brightness, clearness, hiss in the pauses, level
from distil import *; import soundfile as sf,hear,warnings; warnings.simplefilter('ignore')
S=Say(); T=json.load(open('fast/texts.json')); N=['F5','M5','BritishWoman','BritishMan','NewYorkWoman','NewYorkMan']
TX=[T['en'][i] for i in(1,3,4,5,9,11)]; Q=[S.item('en',x,v,seed=50+i) for v in N for i,x in enumerate(TX)]
def euler(q,n):
    x=q['z']
    with torch.no_grad():
        for k in range(n): c,u=S.cu(q,x,k/n); x=x+(4*c-3*u)/n
    return x
def feats(a):
    a=a.cpu().numpy().astype(np.float64); p,rng,cl=hear.pitch(a); f=np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(a,2048)[::512]*np.hanning(2048)))**2; fr=np.fft.rfftfreq(2048,1/44100); e=10*np.log10(f.sum(1)+1e-9); loud=e>e.max()-35; hi=10*np.log10(f[loud][:,fr>4000].sum()/f[loud].sum())
    mov=np.abs(np.diff(np.log10(f[loud]+1e-6),axis=0)).mean()*10; return [12*np.log2(p/100),rng,hi,cl,np.percentile(e,3)-np.percentile(e,95),10*np.log10((a**2).mean()),mov]
ways={'64 passes':lambda q:S.ref(q),'today (8)':lambda q:euler(q,8),'5 passes':lambda q:euler(q,5)}
for f in sys.argv[1:]:
    d=torch.load(f,weights_only=False); st=Student(d['rank']); st.load_state_dict(d['state']); st.put(); ways[f[5:-3]]=lambda q,st=st,ts=G32[::8//d['k']]:torch.no_grad()(st.run)(q,q['z'],ts)
base=None; print('                 pitch  its range  brightness  clearness  quietest  level  liveliness | sound off by')
for n,w in ways.items():
    A_=[S.sound(w(q)) for q in Q]; F_=np.array([feats(a) for a in A_])
    if base is None: base=(F_,A_)
    print(f'{n:15}',*(f'{v:9.2f}' for v in F_.mean(0)),f' | {np.mean([far(a,b) for a,b in zip(A_,base[1])]):.2f} dB',flush=True)
