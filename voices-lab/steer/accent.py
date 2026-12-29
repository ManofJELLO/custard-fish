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
if __name__!='__main__': raise SystemExit
P="I was coming home on the bus last night, and I had a nice cup of coffee and some butter pie. It's much better than the one my mother used to make."
R={'plain':(P,'en'),
 'manchester':("I wuz coomin' 'ome on the booss last nite, and I 'ad a nice coop o' coffeh and soom bootteh pie. It's mooch betteh than the one me moother used to mek.",'en'),
 'new-york':("I was cumin' home on da bus last night, an' I had a nice cup a cawfee an' some buttah pie. It's much bettah than da one my muddah used ta make.",'en'),
 'southern':("Ah wuz comin' home on the bus last naht, and Ah had a nahss cup uh cawfee and some butter pah. It's much better'n the one mah mama used to make.",'en'),
 'french-tag':(P,'fr'),'spanish-tag':(P,'es'),'german-tag':(P,'de')}
probe.init()
for v in('F5','M5'):
    for n,(t,l) in R.items():
        a=sayl(V[v],t,l); wavfile.write(f'accent/{v}-{n}.wav',44100,(np.tanh(a*2.2)*32767).astype(np.int16)); print(v,n,round(len(a)/44100,1),np.round(measure(a),1))
