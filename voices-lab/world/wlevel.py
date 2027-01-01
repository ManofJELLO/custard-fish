# does a voice's volume waver? loudness of each syllable-sized piece through a sentence, the same sentences for every voice. CORPUS=spanish wlevel.py
from wmake import *; import wsay_text as W_; from scipy.signal import butter,sosfilt,sosfiltfilt
O4=torch.load('ours4.pt'); M=torch.load(HOME+'made.pt',weights_only=False); N=torch.load(W0+'nigeria/made.pt',weights_only=False); HP=butter(2,120,'hp',fs=44100,output='sos'); SH=butter(1,1500,'hp',fs=44100,output='sos')
def env(a): # dB every 10 ms, 50 ms windows, roughly as the ear weighs it
    a=np.asarray(a,dtype=np.float64); a=sosfilt(HP,a); a=a+.58*sosfilt(SH,a); e=np.convolve(a*a,np.hanning(2205)/np.hanning(2205).sum(),'same')[::441]; return 10*np.log10(e+1e-12)
def peaks(a): # loudness of the syllables: local tops of the envelope
    e=env(a); t=e.max(); k=[i for i in range(6,len(e)-6) if e[i]==e[i-6:i+7].max() and e[i]>t-25]; return np.array(k)/100,e[k]
def look(s,d,tx,l):
    sd=[];jump=[];drop=[];sent=[];slow=[]
    for seed in(1,2,3):
        A=talk_(s,d,tx,l,seed=seed); g=[]
        for a in A:
            k,p=peaks(a)
            if len(p)<5: continue
            sd.append(p.std()); jump.append(np.percentile(np.abs(np.diff(p)),90)); c=np.polyfit(k,p,1); drop.append(c[0]*(k[-1]-k[0])); g.append(10*np.log10((10**(p/10)).mean())); q=np.array([p[max(0,i-1):i+2].mean() for i in range(len(p))]); slow.append(np.ptp(q))
        sent.append(np.ptp(g))
    return tuple(float(np.mean(x)) for x in(sd,jump,drop,slow,sent))
T_en=EN+W_.EX['en'][:3]; T_es=W_.SAY.get(LANG_,EN)+native(6)
V_={'F5':style('F5'),'M5':style('M5'),'app British woman':O4['gb-f'],'app British man':O4['gb-m2'],'app US woman':O4['ny-f-more'],'app US man':O4['ny-m-more'],'Nigeria F':N['F away'],'Nigeria M':N['M away']}
for g in [g for g in 'FM' if g+' away' in M]: V_.update({f'Spanish {g} plain blend':M[g+'+0'],f'Spanish {g} crisp .6':M[g+'+0.6'],f'Spanish {g} + pace':M[g],f'Spanish {g} final':M[g+' away']})
if __name__=="__main__":
  for l,tx in(('en',T_en),(LANG_,T_es)):
      print('==',l,'| spread of syllables dB, biggest jumps, drift start to end, slow swing, sentence to sentence')
      for n,(s,d) in V_.items(): print('%-24s %.1f  %.1f  %+.1f  %.1f  %.1f'%(n,*look(s,d,tx,l)),flush=True)
