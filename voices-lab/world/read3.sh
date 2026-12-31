cd ~/.cache/fsc-vctk; HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 CORPUS=spanish PEOPLE=people2 systemd-run --user --scope -q -p MemoryMax=4500M -p MemorySwapMax=0 choom -n 900 -- gpu/bin/python -u -W ignore ~/.cache/fsc-world/$1 2>&1 | grep -v "Loading\|^check"
cd ~/fsc-supertonic/crates/fsc-audio; FSC_CLIPS=$HOME/.cache/fsc-world/listen/read40 ../../target/release/build/fsc-audio/24d6301699399c91/out/fsc_audio-24d6301699399c91 --ignored phone_clips_heard 2>&1 | grep "test result"
python3 - <<'PY'
import os,collections,glob,json
L=os.path.expanduser('~/.cache/fsc-world/listen/read40/'); f=glob.glob(L+'whisper-*.txt')[0]; I=json.load(open(L+'info.json')); R=collections.defaultdict(list)
for l in open(f): k,_,h=l.rstrip('\n').split('\t'); R[k.split('-')[0]].append(h)
for i,(n,near,ready,_) in I.items(): b=[h for h in R[i] if ' read ' not in ' '+h.lower()+' ']; print('%-24s wrong %2d of %d | nearest person %.2f, ready voice %.2f'%(n,len(b),len(R[i]),near,ready),collections.Counter(b).most_common(2))
PY
