#!/bin/bash
# U5: Qwen4's draft with its input normed a stream at a time ("group", the default) or as one row ("whole"), in windows of 2 (one guess at a
# time, the card's default) and 3.  128 greedy tokens each, UD-IQ2_XS.   u5.sh ENGINE RUNS [PROMPT ...]     (rows of suite up-hnorm in bench.db)
W=~/2gbvram; E=$1 N=$2; shift 2; P=${*:-p1 p2 p3 c1 c2 c3}
export ENGINE=$E MODEL=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
exec 9> $W/bench.lock
for r in $(seq "$N"); do for p in $P; do f=$W/m7/$p.ids; [ -e "$f" ] || f=$W/m5/$p.ids
  flock 9
  for v in group-2 whole-2 group-3 whole-3; do
    STRATA_MTP_HNORM=${v%-*} "$(dirname "$0")/ebench-locked.sh" up-hnorm "$p/$v" "$r" "$f" --max-new 128 --window "${v#*-}" | tail -n 1
  done; flock -u 9; done; done
