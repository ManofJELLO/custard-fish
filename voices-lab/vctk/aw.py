import pickle,numpy as np,json; from contour import G,T,m; V=json.load(open(__import__('huggingface_hub').hf_hub_download('facebook/wav2vec2-lv-60-espeak-cv-ft','vocab.json'))); I={v:k for k,v in V.items()}
IPA=[i for i in range(len(I)) if I[i] not in('<pad>','<s>','</s>','<unk>','|')]; at={I[q]:j for j,q in enumerate(IPA)}
X,SEQ=pickle.load(open('phon.pkl','rb')); G={k:v.split() for k,v in G.items()}
for t in ('004','008','011','013','018','022','023','024'): print(t,' '.join(I[q] for q in SEQ[t])[:230])
def test(name,cond,up,dn):
    r={}
    for s in sum(G.values(),[]):
        z=[]
        for t in SEQ:
            if (s,t) not in X: continue
            x=np.exp(X[(s,t)])
            for i,q in enumerate(SEQ[t]):
                if cond(SEQ[t],i,t): p=x[i]; u=np.nansum(p[[at[c] for c in up if c in at]]); d=np.nansum(p[[at[c] for c in dn if c in at]]); z.append(np.log10((u+.01)/(d+.01)))
        if z: r[s]=np.nanmean(z)
    A=lambda g:[round(float(r[s]),2) for s in G[g] if s in r]; print(name,len(z),'ny',A('ny'),'us %.2f sd %.2f range %.2f..%.2f'%(np.mean(A('us')),np.std(A('us')),min(A('us')),max(A('us'))),'uk %.2f'%np.mean(A('north')+A('south')))
S=lambda *a:(lambda q,i,t:I[q[i]] in a)
test('aw (thought) raised',S('ɔ','ɔː','oː'),['oː','ɔː','oʊ','ʊ'],['ɑː','ɔ','a','ʌ'])
test('r kept after vowel',S('ɚ','ɜː','ɔːɹ','ɑːɹ','ɪɹ','ɛɹ','oːɹ'),['ɚ','ɜː','ɔːɹ','ɑːɹ','ɛɹ','ɪɹ','ɹ','oːɹ'],['ə','ɐ','ɔː','ɑː','oː','eə','iə'])
test('short a raised',S('æ'),['ɛ','eə','eɪ','ɪ','iə'],['æ','a'])
test('th as t/d',S('ð','θ'),['d','t','f','v'],['ð','θ'])
test('oh',S('oʊ'),['oʊ'],['əʊ','ɔ','oː','aʊ','ɑː'])
test('long i back',S('aɪ'),['ɔɪ','ɑː','ɔ'],['aɪ'])
