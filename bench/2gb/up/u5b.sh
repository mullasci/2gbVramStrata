#!/bin/bash
# U5's windows of 3 need more room than the card's own settings leave: windows of 2 and 3 with a small prompt batch, staging buffer and context,
# where both fit, the draft's input normed as one row.   u5b.sh ENGINE RUNS     (suite up-win3)
W=~/2gbvram; export ENGINE=$1 STRATA_MTP_HNORM=whole MODEL=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf; exec 9<> $W/bench.lock; cd "$(dirname "$0")" || exit 1
for r in $(seq "$2"); do for p in p1 p2 p3 c1 c2; do f=$W/m7/$p.ids; [ -e "$f" ] || f=$W/m5/$p.ids; flock 9
  for w in 2 3; do ./ebench-locked.sh up-win3 $p/$w $r $f --max-new 128 --window $w --max-context 4096 --kv-resident 1024 --prompt-batch 32 --stage-mib 16 | tail -n 1; done; flock -u 9; done; done
