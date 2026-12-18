#!/bin/bash
# night9.sh - suite m2-final: M2, the prompt, on the engine as committed, with no settings flag (the card's own:
# prompt batches of 384 with llama.cpp's MMQ, 256 with Strata's own products), against llama.cpp on the same prompt:
#   plong/auto          the MMQ build (-DSTRATA_FOURGBVRAM_MMQ=ON), the 2,541-token prompt, 64 tokens of answer
#   plong/nodraft-off   the same with --no-draft --no-gpu-experts: the standing gate, the same answer as plong/auto
#   plong/auto-own      Strata's own build (no MMQ), the same prompt
#   pN/auto             the MMQ build, the short prompts, 128 tokens: decode as in M1 (a prompt under 32 tokens
#                       takes no batch product), answers against parity pN/no-draft
#   plong3/auto         the MMQ build, a 7,623-token prompt (the long one three times): VRAM near a full context
#   plong/llama         llama-bench, the same 2,541 tokens: -p 2541 -n 0 -ub 128 -fa on -t 10
# Every test 3 times, each run in its own process, the rounds interleaved.  Log: night9/log.txt; then night9/DONE.
set -u
W=~/2gbvram; N=$W/night9; LOG=$N/log.txt
mkdir -p "$N"; rm -f "$N/DONE"
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
cd "$W" || exit 1
E=bench/ebench.sh; L=bench/lbench.sh
MMQ=$W/2gbVramStrata/build-sm61-mmq/strata-fourgbvram
OWN=$W/2gbVramStrata/build-sm61/strata-fourgbvram
say "m2-final (MMQ $MMQ, own $OWN)"
for run in 1 2 3; do
    ENGINE=$MMQ $E m2-final "plong/auto" $run prompts/plong.ids --max-new 64
    ENGINE=$MMQ $E m2-final "plong/nodraft-off" $run prompts/plong.ids --max-new 64 --no-draft --no-gpu-experts
    ENGINE=$OWN $E m2-final "plong/auto-own" $run prompts/plong.ids --max-new 64
    for p in p1 p2 p3; do
        ENGINE=$MMQ $E m2-final "$p/auto" $run prompts/$p.ids --max-new 128
    done
    ENGINE=$MMQ $E m2-final "plong3/auto" $run prompts/plong3.ids --max-new 8
    $L m2-final "plong/llama" $run -p 2541 -n 0 -ub 128 -fa on -t 10
done >> "$LOG" 2>&1
say "done"
touch "$N/DONE"
