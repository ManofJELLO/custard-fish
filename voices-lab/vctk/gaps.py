# what's heard where nobody speaks: level in the pauses (dB under the speech), its loudest moment, and roughness while speaking
import onnxruntime as ort,os; import numpy as np
from scipy.signal import resample_poly,butter,sosfilt
_o=ort.SessionOptions(); _o.intra_op_num_threads=2; VAD=ort.InferenceSession(os.path.expanduser('~/.local/share/fsc/models/silero_vad.onnx'),_o,providers=['CPUExecutionProvider'])
def vad(a): # a at 44.1k -> speech likelihood for each 32 ms
    x=resample_poly(a,160,441).astype(np.float32); x=x*(.08/max(1e-6,np.sqrt((x**2).mean()))); st=np.zeros((2,1,128),np.float32); ctx=np.zeros(64,np.float32); r=[]
    for i in range(0,len(x)-511,512):
        c=x[i:i+512]; p,st=VAD.run(None,{'input':np.concatenate([ctx,c])[None],'state':st,'sr':np.array(16000,np.int64)}); ctx=c[-64:]; r.append(float(p[0,0]))
    return np.array(r)
HP=butter(4,120,'hp',fs=44100,output='sos')
def gaps(a): # -> dict: list of pauses inside the speech (length, median level, loudest 30 ms), dB against the speaking level
    a=sosfilt(HP,a); n=441; e=np.sqrt(np.convolve(a*a,np.ones(n*3)/(n*3),'same')[::n]+1e-12); sp=np.sqrt((e[e>np.percentile(e,95)*.15]**2).mean()); db=20*np.log10(e/sp); p=vad(a); q=np.interp(np.arange(len(db))/100,np.arange(len(p))*.032+.016,p); on=np.flatnonzero(q>.5); r=[]
    if len(on)<2: return r
    quiet=q<.35; i=on[0]
    while i<on[-1]:
        if quiet[i]:
            j=i
            while j<on[-1] and quiet[j]: j+=1
            if j-i>=12: m=db[i+4:j-4]; r.append(((j-i)/100,float(np.median(m)),float(m.max())))
            i=j
        else: i+=1
    return r
TX=["Good morning, everyone. Your first meeting is at half past nine, and the weather should stay dry until the afternoon.","I found three files, but only one of them has changed since Friday, so I left the others alone.","Well, the short answer is no. The longer answer, if you want it, takes about five minutes to explain.","There's milk, bread, and butter on the list, and I can add coffee, tea, or anything else you need.","First, open the settings; then, under sound, pick the microphone, and finally, press the test button."]
