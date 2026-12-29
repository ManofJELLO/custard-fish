# which sounds were said: a phoneme recogniser's reading of a clip
import torch,json,numpy as np,os
from huggingface_hub import hf_hub_download
from transformers import Wav2Vec2ForCTC
from scipy.signal import resample_poly
N='facebook/wav2vec2-lv-60-espeak-cv-ft'; V=json.load(open(hf_hub_download(N,'vocab.json'))); I={v:k for k,v in V.items()}
import gc,ctypes
net_=Wav2Vec2ForCTC.from_pretrained(N,dtype=torch.float16).to('cuda').eval(); gc.collect(); ctypes.CDLL('libc.so.6').malloc_trim(0)
def logp(a,sr=44100): # 20 ms frames x sounds
    x=resample_poly(np.asarray(a,dtype=np.float64),160,441) if sr==44100 else np.asarray(a); x=(x-x.mean())/(x.std()+1e-7)
    with torch.no_grad(): return torch.log_softmax(net_(torch.tensor(x,dtype=torch.float16,device='cuda')[None]).logits[0].float(),-1).cpu().numpy()
def read(lp):
    p=lp.argmax(1); o=[]; last=-1
    for q in p:
        if q!=last and I[q] not in('<pad>','<s>','</s>','<unk>','|'): o.append(I[q])
        last=q
    return ' '.join(o)
if __name__=='__main__':
    from enc import clip
    for k in('p236_003','p244_003','p225_003','p294_003','p236_010','p229_010','p294_010','p236_022','p225_022','p294_022'):
        if os.path.exists(f'clips/{k}.flac'): print(k,read(logp(clip(k).numpy())))
