#!/bin/bash
# the block keys in pinned RAM (STRATA_QSA_KB=host) on p5k against the card, then m5long.sh
W=~/2gbvram; R=$W/m5/m5r; E=$W/m5/build/strata-fourgbvram; M=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
(
  exec 9>"$W/bench.lock"; flock 9
  for cfg in host card; do
    d=$R/p5k-kb$cfg; mkdir -p $d
    STRATA_QSA_KB=$cfg $E --model $M --tokens @$W/m5/long/p5k.ids --max-new 64 --no-draft --max-context 8192 > $d/out 2> $d/err
    echo "$(date "+%F %T") kb $cfg: exit $?, tokens vs the card: $(cmp -s $d/out $R/p5k-card-1/out && echo same || echo DIFFERENT) | $(grep -E "^prompt " $d/err | cut -c1-90)" >> $R/log.txt
  done
)
rm -f $W/m5/m5long/log.txt; $W/m5/m5long.sh
