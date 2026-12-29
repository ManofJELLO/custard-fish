import sys,os,re,glob,json,collections,numpy as np,soundfile as sf; sys.path.insert(0,os.path.expanduser('~/.cache/fsc-vctk'))
from multiprocessing import Pool
R=os.path.expanduser('~/.cache/fsc-aaf/x/African_Accented_French/'); TX={}
for l in open(R+'transcripts/train/yaounde/fn_text.txt',encoding='utf8'):
    k,_,t=l.strip().partition('.wav '); TX[os.path.basename(k)]=re.sub(r"\s+",' ',t.replace("' ","'")).strip()
def one(s):
    import parselmouth
    fs=sorted(glob.glob(R+f'speech/train/yaounde/read/{s}/*.wav')); L=[];N=[];P=[];hi=[];n=0;D=[]
    for f in fs:
        a,sr=sf.read(f); D.append(len(a)/sr)
        if len(a)<sr*1.5: continue
        e=np.sqrt(np.convolve(a*a,np.ones(320)/320,'same')[::160]+1e-14); sp=np.percentile(e,90); L.append(20*np.log10(sp)); N.append(20*np.log10(np.percentile(e,5)/sp)); n+=1
        X=np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(a,512)[::160]*np.hanning(512)))**2; X=X[X.sum(1)>np.percentile(X.sum(1),60)].mean(0); hi.append(10*np.log10(X[205:250].sum()/X[3:].sum()))
        if n%8==0: q=parselmouth.Sound(a,sr).to_pitch_ac(pitch_floor=65,pitch_ceiling=400).selected_array['frequency']; q=q[q>0]; P+=[np.median(q)] if len(q)>20 else []
    return s,len(fs),sum(D),float(np.median(L)),float(np.median(N)),float(np.median(hi)),float(np.median(P)),float(np.max(np.abs(a)))
if __name__=='__main__':
    S=sorted(os.listdir(R+'speech/train/yaounde/read')); print(len(TX),list(TX.items())[:3])
    with Pool(4) as p: r=p.map(one,S)
    json.dump(r,open('spk.json','w')); r.sort(key=lambda x:x[4])
    for x in r: print('%s clips %d %.0f s level %.0f noise %.0f dB, 6.4-7.8k %.0f dB, pitch %.0f'%x[:7],TX.get(x[0]+'-0010'))
