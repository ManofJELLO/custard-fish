# pair.sh australia canada ...: from made.pt to voices to hear: away from people, steady, checked on new takes, a sample
cd ~/.cache/fsc-world; export PEOPLE=people2 MEM=4500M NEAR=.43 W8=4 ESS=-8; S=~/.cache/fsc-vctk/safe.sh; W=~/.cache/fsc-world
for c in "$@"; do export CORPUS=$c; ok=1
  for s in waway wsearch wcheck; do bash $S $W/$s.py > $c/$s.log 2>&1 || { echo "$c $s FAILED"; tail -4 $c/$s.log; ok=0; break; }; done
  grep -h "away  " $c/waway.log | cut -c1-280; [ -f $c/wsearch.log ] && grep chosen $c/wsearch.log | cut -c1-240; [ $ok = 1 ] && { cut -c1-320 $c/wcheck.log; ffmpeg -v error -y -i listen/$c.wav -c:a libmp3lame -b:a 256k listen/$c.mp3; ls -la listen/$c.mp3; }
done
