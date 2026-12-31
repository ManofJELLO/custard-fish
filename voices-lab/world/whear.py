# what whisper hears in a sample, piece by piece
import sys,numpy as np,soundfile as sf; from scipy.signal import resample_poly; from faster_whisper import WhisperModel
import glob,os; M=WhisperModel(os.environ.get('WM','small'),device='cpu',compute_type='int8',cpu_threads=4)
for f in sys.argv[1:]:
    a,sr=sf.read(f); a=resample_poly(a,160,441).astype('f'); print('==',os.path.basename(f))
    e=np.sqrt(np.convolve(a*a,np.ones(1600)/1600,'same')); on=np.convolve((e>.006).astype(float),np.ones(4000),'same')>0; i=0
    while i<len(on):
        if on[i]:
            j=i
            while j<len(on) and on[j]: j+=1
            if j-i>12000: s,inf=M.transcribe(np.pad(a[i:j],4000),beam_size=5); print('%5.1f %s %s'%(i/16000,inf.language,' '.join(x.text.strip() for x in s)))
            i=j
        i+=1
