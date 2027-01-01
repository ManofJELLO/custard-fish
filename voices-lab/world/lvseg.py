# LibriVox parts cut at the pauses into clips of 3-10 s, 44.1 kHz; the first 70 s (the announcement) left out. lvseg.py russia
import sys,os,json,subprocess,numpy as np,soundfile as sf; from multiprocessing import Pool
H=os.path.expanduser('~/.cache/fsc-world/'+sys.argv[1]+'/'); N=46
def cut(p):
    q,who,b=p; x=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',H+'mp3/'+q,'-ac','1','-ar','44100','-f','f32le','-'],capture_output=True).stdout,dtype='<f4').astype('f'); sr=44100; x=x[70*sr:-20*sr] if len(x)>150*sr else x[25*sr:-8*sr]
    if len(x)<30*sr: return []
    h=441; e=np.sqrt(np.add.reduceat(x[:len(x)//h*h]**2,np.arange(0,len(x)//h*h,h))/h); loud=np.percentile(e,90); on=np.convolve(e>loud*.06,np.ones(5),'same')>0; i=0; S=[]
    while i<len(on): # pieces between pauses of 0.28 s or more
        if on[i]:
            j=i
            while j<len(on) and on[j:j+28].any(): j+=1
            S.append((i,j)); i=j
        else: i+=1
    C=[]; k=0
    while k<len(S):
        a,b_=S[k]; m=k
        while b_-a<450 and m+1<len(S) and S[m+1][1]-a<950 and S[m+1][0]-b_<90: m+=1; b_=S[m][1]
        if 300<=b_-a<=980: C.append((a,b_))
        k=m+1
    C=C[::max(1,len(C)//N)][:N]; o=[]
    for n,(a,b_) in enumerate(C):
        y=x[max(0,a-25)*h:(b_+25)*h]; w=''.join(c if c.isalnum() else '_' for c in who); f=f'lv_{w}_{q[-14:-4].replace(" ","_")}_{n:02d}.wav'; sf.write(H+'raw/'+f,y,sr,subtype='PCM_16'); o.append((f,'lv_'+w,'',sr))
    return o
if __name__=='__main__':
    with Pool(4) as p: A=[y for x in p.map(cut,json.load(open(H+'parts.json')),chunksize=1) for y in x]
    json.dump(A,open(H+'lvclips.json','w')); print(sys.argv[1],len(A),'clips',len({a[1] for a in A}),'readers')
