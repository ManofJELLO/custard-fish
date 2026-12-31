# three small things that were in fsc-aaf/enc8.py, which needs the deleted Cameroon recordings' transcripts to load
import os,numpy as np; from scipy.signal import resample_poly
A_=os.path.expanduser('~/.cache/fsc-aaf/')
def low(y): return resample_poly(resample_poly(np.asarray(y,dtype=np.float64),160,441),441,160)[:len(y)].astype('f')
def nice(t): t=t.strip(); return t[0].upper()+t[1:]+('' if t[-1] in '.?!' else '.')
