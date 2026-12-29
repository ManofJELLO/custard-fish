import json,soundfile as sf,re
from scipy.signal import resample_poly as RS
from faster_whisper import WhisperModel
from contour import T
w=WhisperModel('small.en',device='cpu',compute_type='int8'); out={}
for t,x in T.items():
    s,_=w.transcribe(RS(sf.read(f'ref/{t}.wav')[0],160,441).astype('float32'),word_timestamps=True,language='en',initial_prompt=x); out[t]=[(re.sub('[^a-z]','',v.word.lower()),v.start,v.end) for g in s for v in g.words]
json.dump(out,open('words.json','w')); print(out['003'][:9])
