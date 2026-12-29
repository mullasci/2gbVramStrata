#!/bin/bash
# U5: Qwen4 with the card's own settings in windows of 2 and of 3 (one copy of the recurrent state on the card for both), the draft's input
# normed as one row or a stream at a time.   u5c.sh ENGINE RUNS [PROMPT ...], VARIANTS="group-2 whole-3" for these only     (suite up-u5)
W=~/2gbvram; export ENGINE=$1 STRATA_SNAP_PLACES=1 MODEL=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf; N=$2; shift 2
exec 9<> $W/bench.lock; cd "$(dirname "$0")" || exit 1
for r in $(seq "$N"); do for p in ${*:-p1 p2 p3 s1 c1 c2 c3}; do f=$W/m7/$p.ids; [ -e "$f" ] || f=$W/m5/$p.ids; flock 9
  for v in ${VARIANTS:-group-2 whole-2 group-3 whole-3}; do STRATA_MTP_HNORM=${v%-*} ./ebench-locked.sh up-u5 $p/$v $r $f --max-new 128 --window ${v#*-} | tail -n 1; done
  flock -u 9; done; done
