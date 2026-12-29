import sys; from lab import *; OUT=torch.load(A_+'loop.pt'); H=json.loads(sys.argv[1]) # {file: [[voice, language], ...]}
Fr=["Bonjour ! Merci de votre visite.","Il fera beau demain, avec un peu de vent dans l'après-midi.","Votre rendez-vous avec le docteur est mercredi matin, à neuf heures trente.","Je n'ai rien trouvé à ce sujet. Voulez-vous que je regarde ailleurs ?"]
En=["Hello! Thank you for your visit.","The weather tomorrow looks mostly sunny, with some wind in the afternoon.","Your meeting with the doctor is on Wednesday morning, at half past nine.","I couldn't find anything about that. Should I search the web instead?"]
Z=lambda s:np.zeros(int(44100*s)); B=np.sin(np.arange(4410)*2*np.pi*660/44100)*np.hanning(4410)*.05; lev=lambda a:a*(.1/np.sqrt((a[np.abs(a)>.01]**2).mean())); L=A_+'listen3/'; os.makedirs(L,exist_ok=True)
Q=torch.load(A_+'cameroon2.pt')
for n,parts in H.items():
    o=[]
    for k,(vn,lang) in enumerate(parts,1):
        o+=[x for _ in range(k) for x in(B,Z(.12))]+[Z(.3)]
        if vn.startswith('rec '): A=[np.float64(sf.read(A_+f'clean/{q}.wav')[0]) for q in [q for q in C_ if q.startswith(vn[4:])][6:10]]
        else: x=style(vn) if len(vn)==2 else OUT[vn] if vn in OUT else Q[vn]; A=[say(*x,t,lang=lang,sp=1 if len(vn)==2 else .9) for t in (Fr if lang=='fr' else En)]
        for a in A: o+=[lev(a),Z(.35)]
        o.append(Z(.5))
    y=np.concatenate(o); y*=min(1,.97/abs(y).max()); sf.write(L+n+'.wav',y,44100,subtype='PCM_16'); print(n,round(len(y)/44100),'s',flush=True)
