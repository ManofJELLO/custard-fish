from probe import *
from scipy.io import wavfile
import probe
def sayl(style,text,lang='en'):
    # as probe.say, with another language's tag
    t=f'<{lang}>'+unicodedata.normalize('NFKD',text)+f'</{lang}>'; ids=np.array([[probe.IDX[ord(c)] for c in t]],np.int64); m=np.ones((1,1,ids.shape[1]),np.float32); ttl,dp=style; SS=probe.SS
    dur=float(np.ravel(SS['duration_predictor'].run(None,{'text_ids':ids,'style_dp':dp,'text_mask':m})[0])[0])/1.05
    emb=SS['text_encoder'].run(None,{'text_ids':ids,'style_ttl':ttl,'text_mask':m})[0]; L=math.ceil(dur*44100/3072); x=np.random.default_rng(1).standard_normal((1,144,L)).astype(np.float32); lm=np.ones((1,1,L),np.float32)
    for i in range(8): x=SS['vector_estimator'].run(None,{'noisy_latent':x,'text_emb':emb,'style_ttl':ttl,'text_mask':m,'latent_mask':lm,'current_step':np.array([i],np.float32),'total_step':np.array([8],np.float32)})[0]
    return np.ravel(SS['vocoder'].run(None,{'latent':x})[0])[:int(dur*44100)]
