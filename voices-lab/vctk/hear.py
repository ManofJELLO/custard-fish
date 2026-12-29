# what a clip sounds like: whose voice (CAM++), pitch, clearness
import numpy as np,onnxruntime as ort,parselmouth
from scipy.signal import resample_poly
_s=ort.InferenceSession(__import__('os').path.expanduser('~/.local/share/fsc/models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx'),providers=['CPUExecutionProvider']); _in=_s.get_inputs()[0].name
def _fb():
    f=np.arange(257)*16000/512; h=lambda z:1127*np.log(1+z/700); p=np.linspace(h(20),h(8000),82); q=h(f); return np.array([np.clip(np.minimum((q-p[i])/(p[i+1]-p[i]),(p[i+2]-q)/(p[i+2]-p[i+1])),0,None) for i in range(80)])
_M=_fb(); _w=(.5-.5*np.cos(2*np.pi*np.arange(400)/399))**.85
def who(a): # a at 44.1 kHz
    x=resample_poly(np.asarray(a,dtype=np.float64),160,441)*32768; f=np.lib.stride_tricks.sliding_window_view(x,400)[::160].copy(); f-=f.mean(1,keepdims=True); f[:,1:]-=.97*f[:,:-1]; f[:,0]*=.03; e=np.log(np.abs(np.fft.rfft(f*_w,512))**2@_M.T+1.2e-7); e-=e.mean(0)
    v=_s.run(None,{_in:e[None].astype(np.float32)})[0].reshape(-1); return v/np.linalg.norm(v)
def pitch(a):
    s=parselmouth.Sound(np.asarray(a,dtype=np.float64),44100); f=s.to_pitch_ac(pitch_floor=65,pitch_ceiling=450).selected_array['frequency']; f=f[f>0]; h=s.to_harmonicity_cc().values; return float(np.median(f)),float(12*np.log2(np.percentile(f,90)/np.percentile(f,10))),float(h[h>0].mean())
