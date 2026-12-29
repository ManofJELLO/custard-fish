# how long voices really take: the speech itself on everyday sentences, against F5
from lean import *; from gaps import TX
EV=["Does the U S ever start one?","May I run a command?","The strongest economy is still the U S by some way.","It should be dry today, with some sun in the afternoon.","I found two files that look like what you want.","Yes, the tests have passed. Shall I fix the rest?","Your next meeting is with the dentist on Tuesday at four."]+TX[:2]
def span(a): e=np.sqrt(np.convolve(a*a,np.ones(882)/882,'same')); on=np.flatnonzero(e>e.max()*.04); return on[0]/44100,(on[-1]-on[0])/44100,(len(a)-on[-1])/44100
def spoken(v,s,d,seeds=(1,2)):
    with torch.no_grad(): return np.array([np.mean([span(v.audio(v.latent([t],s,q,seed=sd)[0])[0].cpu().numpy()[:int(float(q)*44100)]) for sd in seeds],0) for t in EV for q in [v.secs([t],d)]])
