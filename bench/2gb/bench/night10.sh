#!/bin/bash
# night10.sh - suite m3-final: M3 as merged (the workers' spin by the clock, the IQ2_XS / IQ3_XXS experts unpacked
# at load), the MMQ build, no settings flag:
#   pN/auto            the short prompts, 128 tokens: decode against M1 / M2 and the M3 target
#   pN/auto-nounpack   the same with STRATA_CPU_UNPACK=0: the spin alone
#   pN/nodraft-off     --no-draft --no-gpu-experts: plain decoding, every expert on the CPU (the standing gate:
#                      the same answers as pN/auto)
#   plong/auto         the 2,541-token prompt, 64 tokens: the prompt rate and decode after it
# Every test 3 times, each run in its own process, the rounds interleaved.  Log: night10/log.txt; then DONE.
set -u
W=~/2gbvram; N=$W/night10; LOG=$N/log.txt
mkdir -p "$N"; rm -f "$N/DONE"
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
cd "$W" || exit 1
E=bench/ebench.sh
export ENGINE=$W/2gbVramStrata/build-sm61-mmq/strata-fourgbvram
say "m3-final (engine $ENGINE)"
for run in 1 2 3; do
    for p in p1 p2 p3; do
        $E m3-final "$p/auto" $run prompts/$p.ids --max-new 128
        STRATA_CPU_UNPACK=0 $E m3-final "$p/auto-nounpack" $run prompts/$p.ids --max-new 128
        $E m3-final "$p/nodraft-off" $run prompts/$p.ids --max-new 128 --no-draft --no-gpu-experts
    done
    $E m3-final "plong/auto" $run prompts/plong.ids --max-new 64
done >> "$LOG" 2>&1
say "done"
touch "$N/DONE"
