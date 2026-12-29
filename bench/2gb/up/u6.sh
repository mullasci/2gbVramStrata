#!/bin/bash
# U6's ceiling: Qwen4's draft with more of the head's real rows on the card, in a short context where they fit.   u6.sh ENGINE RUNS
W=~/2gbvram; E=$1 N=$2; export ENGINE=$E MODEL=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf; exec 9<> $W/bench.lock
for r in $(seq "$N"); do for p in p1 p2 p3; do flock 9
  for h in 8192 24576 40960; do "$(dirname "$0")/ebench-locked.sh" up-head "$p/$h" "$r" $W/m5/$p.ids --max-new 128 --head-rows $h --max-context 2048 --kv-resident 1024 --prompt-batch 32 --stage-mib 16 | tail -n 1; done
  flock -u 9; done; done
