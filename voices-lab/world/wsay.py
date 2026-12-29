# the finished voices: samples to listen to, and clips for the check that they're understood
from wmake import *; import glob
SAY={'fr':["Bonjour ! Merci de votre visite.","Il fera beau demain, avec un peu de vent dans l'après-midi.","Votre rendez-vous avec le docteur est mercredi matin, à neuf heures trente.","Je n'ai rien trouvé à ce sujet. Voulez-vous que je regarde ailleurs ?"],
'ko':["안녕하세요! 찾아 주셔서 감사합니다.","내일은 대체로 맑고 오후에는 바람이 조금 불겠습니다.","의사 선생님과의 약속은 수요일 아침 아홉 시 반입니다.","그것에 대해서는 아무것도 찾지 못했습니다. 웹에서 찾아볼까요?"],
'ar':["مرحبا! شكرا لزيارتكم.","سيكون الطقس غدا مشمسا في الغالب، مع بعض الرياح بعد الظهر.","موعدك مع الطبيب يوم الأربعاء صباحا، في الساعة التاسعة والنصف.","لم أجد شيئا عن هذا الموضوع. هل تريد أن أبحث في الإنترنت؟"],'en':EN}
EX={'en':["Sorry, I could not reach the server. Do you want me to try again in five minutes?","Your parcel should arrive tomorrow morning, and somebody has to be home to sign for it.","I've saved the file and closed the window.","May I run a command?"]}
Z=lambda s:np.zeros(int(44100*s)); B=np.sin(np.arange(4410)*2*np.pi*660/44100)*np.hanning(4410)*.05; lev=lambda a:a*(.1/np.sqrt((a[np.abs(a)>.01]**2).mean()))
H={'cameroon':(AAF+'/made.pt','fr'),'korea':(W0+'korea/made.pt','ko'),'egypt':(W0+'egypt/made.pt','ar')}
L=W0+'listen/'; os.makedirs(L+'check',exist_ok=True); V_={n+' '+g:(torch.load(f)[g+' away'],l) for n,(f,l) in H.items() for g in 'FM'}; torch.save(V_,W0+'six.pt')
def write(n,parts):
    o=[]
    for k,((s,d),l) in enumerate(parts,1):
        o+=[x for _ in range(k) for x in(B,Z(.12))]+[Z(.3)]
        for a in talk_(s,d,SAY[l],l): o+=[lev(a),Z(.35)]
        o.append(Z(.5))
    y=np.concatenate(o); y*=min(1,.97/abs(y).max()); sf.write(L+n+'.wav',y,44100,subtype='PCM_16'); print(n,round(len(y)/44100),'s',flush=True)
for n,(f,l) in H.items(): write(n,[(V_[n+' F'][0],l),(V_[n+' F'][0],'en'),(V_[n+' M'][0],l),(V_[n+' M'][0],'en')])
O4=torch.load('ours4.pt'); old=torch.load(AAF+'/cameroon2.pt'); write('noise-before-and-after',[(O4['gb-f'],'en'),(old['F+0.6'],'en'),(V_['cameroon F'][0],'en')])
T_={}
for n,((s,d),l) in list(V_.items())+[(p,(style(p),l)) for p in('F5','M5') for l in('fr','ko','ar')]:
    for lg in {l,'en'}:
        tx=SAY[lg]+EX.get(lg,[])
        for i,a in enumerate(talk_(s,d,tx,lg)): k=f"{n.replace(' ','')}_{l}_{lg}_{i}"; sf.write(L+f'check/{k}.wav',resample_poly(a,160,441)*3,16000); T_[k]=tx[i]
    if n not in('F5','M5'): A=talk_(s,d,SAY[l]+[],l)+talk_(s,d,EN+EX['en']); print(n,'scratch %.0f dB %.0f%% background %.2f'%(*streak(A),mos(A)[1]),'pitch %.0f'%pitch(np.concatenate(A))[0],flush=True)
json.dump(T_,open(L+'check/t.json','w'),ensure_ascii=False)
