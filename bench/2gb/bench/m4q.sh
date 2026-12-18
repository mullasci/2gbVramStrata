#!/bin/bash
# m4q.sh - a first look at the Pascal products: p2, 128 tokens, drafted and plain, then the exact kernels; one run each
W=~/2gbvram; cd $W; mkdir -p m4c; rm -f m4c/Q_DONE
export ENGINE=$W/bin/strata-fourgbvram.m4c-a
E=bench/ebench.sh
$E m4c-explore p2/pascal 1 prompts/p2.ids --max-new 128
$E m4c-explore p2/pascal-nodraft-off 1 prompts/p2.ids --max-new 128 --no-draft --no-gpu-experts
STRATA_PASCAL_MMVQ=0 $E m4c-explore p2/exact 1 prompts/p2.ids --max-new 128
touch m4c/Q_DONE
