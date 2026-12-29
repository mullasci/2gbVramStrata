#!/bin/bash
# The end of U3 and U5, after u3.sh: U3's runs that read the model from the disk once more (run 10 + n), U5's three runs with the card's own
# settings, its decoding after 32,000 to 120,000 tokens (saved sessions, suite i4), both steps' answers against today's to the last digit of
# the probabilities, and Qwen4's quality gate with U5.   PARTS chooses.  Builds: ~/2gbvram/up/build (before), up/wbuild (U5).  Log end.txt.
W=~/2gbvram; U=$W/up; R=$U/wsrc; cd $U || exit 1; export PYTHONPATH=$W/pylib; say() { echo "$(date "+%F %T") $*"; }
mkdir -p $W/u5 $W/u3t/build; ln -sfn $U/wbuild $W/u5/build
printf '#!/bin/bash\nSTRATA_FOURGBVRAM_STAGED_TILES=16,32 exec %s "$@"\n' $U/build/strata-fourgbvram > $W/u3t/build/strata-fourgbvram; chmod +x $W/u3t/build/strata-fourgbvram
Q="select suite, substr(test, 1, instr(test, '/') - 1), test, run from runs where suite in ('up-u3', 'up-u3new') and run < 10 and (json_extract(extra, '\$.disk_mib') > 50 or peak_mib < 1000)"
for p in ${PARTS:-again u5 deep bits same gate}; do say "$p"; case $p in
again) python3 -c "import sqlite3, sys; [print(*r) for r in sqlite3.connect('$W/results/bench.db').execute(sys.argv[1])]" "$Q" | while read -r s m t r; do
       e=$U/build; x=""; [ $s = up-u3new ] && e=$U/nbuild && x=max; t=${t#*/}
       STRATA_MMQ_WIDTH=$x ./tiles2.sh $e/strata-fourgbvram $s $m ${t%%/*} $((10 + r)) ${t#*/} < /dev/null; done ;;
u5)    VARIANTS="group-2 whole-3" ./u5c.sh $U/wbuild/strata-fourgbvram 3 ;;
deep)  for w in 2 3; do python3 $W/i4/sess.py run q4 u5-window-$w u5 128 3 a32000,a64000,a120000 -- --window $w; done ;;
bits)  exec 9<>$W/bench.lock; flock 9; python3 $R/bench/2gb/rows/bits.py up u5 q4; python3 $R/bench/2gb/rows/bits.py up u3t; flock -u 9; exec 9>&- ;;
same)  python3 $R/bench/2gb/ck/same_from_start.py q4 u5 ;;
gate)  TREE=$R bash $R/bench/2gb/bench/gate_build.sh u5 q4-iq2xs; tail -n 2 $W/u5/gate/log.txt ;;
esac; done; say "done"
