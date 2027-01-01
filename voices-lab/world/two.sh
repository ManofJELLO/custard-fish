cd ~/.cache/fsc-world; S=~/.cache/fsc-vctk/safe.sh; W=~/.cache/fsc-world; export PEOPLE=people2 MEM=4500M
for c in france germany; do export CORPUS=$c
  for s in "wprep 12" wfit wmake; do set -- $s; bash $S $W/$1.py $2 > $c/$1.log 2>&1 || { echo "$c $1 FAILED"; tail -5 $c/$1.log; break; }; echo "$c $1 done $(date +%T)"; done
  tail -4 $c/wmake.log | cut -c1-300
done
