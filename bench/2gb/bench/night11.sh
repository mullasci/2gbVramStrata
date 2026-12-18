#!/bin/bash
# night11.sh - suite m3-planner: plain decoding with every expert on the CPU (--no-draft --no-gpu-experts), the M3
# build, p2, 128 tokens, STRATA_CPU_PROF=1 (the experts' GB/s a thread, in each run's .err): the planner's CPU model
# is fitted to pN-default and checked against the others.
#   p2/plain           as the engine is (10 threads, IQ2_XS / IQ3_XXS unpacked)
#   p2/plain-nounpack  STRATA_CPU_UNPACK=0: ggml's kernels
#   p2/plain-t5        --threads 5
#   p2/plain-t5-nounpack
# 3 runs each, interleaved.  Log: night11/log.txt; then DONE.
set -u
W=~/2gbvram; N=$W/night11; LOG=$N/log.txt
mkdir -p "$N"; rm -f "$N/DONE"
cd "$W" || exit 1
E=bench/ebench.sh
export ENGINE=$W/2gbVramStrata/build-sm61-mmq/strata-fourgbvram STRATA_CPU_PROF=1
P="--max-new 128 --no-draft --no-gpu-experts"
for run in 1 2 3; do
    $E m3-planner "p2/plain" $run prompts/p2.ids $P
    STRATA_CPU_UNPACK=0 $E m3-planner "p2/plain-nounpack" $run prompts/p2.ids $P
    $E m3-planner "p2/plain-t5" $run prompts/p2.ids $P --threads 5
    STRATA_CPU_UNPACK=0 $E m3-planner "p2/plain-t5-nounpack" $run prompts/p2.ids $P --threads 5
done >> "$LOG" 2>&1
touch "$N/DONE"
