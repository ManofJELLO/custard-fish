# trial.sh: twelve variants at once through the app's engine, under the names of its own twelve voices; the real files are put back at the end
W=~/.cache/fsc-world; R=~/fsc-supertonic; V=$R/crates/fsc-audio/voices; N="BritishWoman BritishMan NewYorkWoman NewYorkMan NigerianWoman NigerianMan LatinAmericanWoman LatinAmericanMan AustralianWoman AustralianMan CanadianFrenchMan ArabicWoman"
[ -z "$(git -C $R status -s)" ] || { echo 'worktree not clean'; exit 1; }
A=(); i=0; : > $W/trial.names; for n in $N; do q="${T[$i]}"; [ -n "$q" ] && { A+=("$n=$q"); echo "$n $q" >> $W/trial.names; }; i=$((i+1)); done
~/.cache/fsc-vctk/gpu/bin/python -W ignore $W/wpack.py $V "${A[@]}" | tail -1
cd $R; cargo test -j 3 -p fsc-audio --release --no-run 2>&1 | grep -oE "target/release/[^ )]*fsc_audio-[0-9a-f]+" > $W/trial.bin; cp $(cat $W/trial.bin) $W/trial.exe; for n in $N; do git show HEAD:crates/fsc-audio/voices/$n.f32 > $V/$n.f32; done; git status -s
cd crates/fsc-audio; FSC_TEST_LANGS=${L:-ar,da,de,el,es,fr,hu,it,ko,lt,nl,pl} FSC_TEST_STYLES=$(cut -d' ' -f1 $W/trial.names | paste -sd,) systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 $W/trial.exe --ignored --nocapture supertonic_round_trip > $W/trial.log 2>&1; grep "test result" $W/trial.log
python3 -I - <<'PY'
import re,os,collections
W=os.path.expanduser('~/.cache/fsc-world/'); nm=dict(l.split() for l in open(W+'trial.names')); d=collections.defaultdict(dict)
for f in('trial.log','all31c.log'):
    for l in open(W+f,errors='replace'):
        m=re.match(r'(\w\w) (\w+): ([\d.]+)% of letters wrong',l)
        if m: d[nm.get(m[2],m[2]) if f=='trial.log' else 'as is: '+m[2]][m[1]]=float(m[3])
ls=sorted(set.intersection(*[set(x) for x in d.values()])); print(len(ls),'languages')
for v,x in sorted(d.items(),key=lambda q:sum(q[1][l] for l in ls)): print('%-34s %.1f%% | %s'%(v,sum(x[l] for l in ls)/len(ls),' '.join('%s %.0f'%(l,x[l]) for l in ls)))
PY
