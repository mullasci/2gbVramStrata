#!/bin/bash
# night12.sh - M3 continued, the card's side: the Pascal products (pascal_mmvq.cuh, on by default on a 6.1 card), the
# MMQ build, binary bin/strata-fourgbvram.m4c-a.  Two suites, 3 runs each, the rounds interleaved:
# suite m3-card:
#   pN/pascal            the short prompts, 128 tokens, no settings flag (the draft, every expert on the CPU)
#   pN/pascal-nodraft    --no-draft --no-gpu-experts: plain decoding (the standing gate: the same answers as pN/pascal)
#   pN/exact             STRATA_PASCAL_MMVQ=0: the exact kernels, the control (M3's answers and speed)
#   plong/pascal         the 2,541-token prompt, 64 tokens: the prompt rate and decode after it
# suite m3-card-planner (STRATA_CPU_PROF=1, p2, 128 tokens, plain decoding as suite m3-planner ran it):
#   p2/plain, p2/plain-nounpack (STRATA_CPU_UNPACK=0), p2/plain-t5 (--threads 5), p2/plain-t5-nounpack
# Log: night12/log.txt; then DONE.
set -u
W=~/2gbvram; N=$W/night12; LOG=$N/log.txt
mkdir -p "$N"; rm -f "$N/DONE"
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
cd "$W" || exit 1
E=bench/ebench.sh
export ENGINE=$W/bin/strata-fourgbvram.m4c-a
say "m3-card (engine $ENGINE)"
for run in 1 2 3; do
    for p in p1 p2 p3; do
        $E m3-card "$p/pascal" $run prompts/$p.ids --max-new 128
        $E m3-card "$p/pascal-nodraft" $run prompts/$p.ids --max-new 128 --no-draft --no-gpu-experts
        STRATA_PASCAL_MMVQ=0 $E m3-card "$p/exact" $run prompts/$p.ids --max-new 128
    done
    $E m3-card "plong/pascal" $run prompts/plong.ids --max-new 64
done >> "$LOG" 2>&1
say "m3-card-planner"
P="--max-new 128 --no-draft --no-gpu-experts"
for run in 1 2 3; do
    STRATA_CPU_PROF=1 $E m3-card-planner "p2/plain" $run prompts/p2.ids $P
    STRATA_CPU_PROF=1 STRATA_CPU_UNPACK=0 $E m3-card-planner "p2/plain-nounpack" $run prompts/p2.ids $P
    STRATA_CPU_PROF=1 $E m3-card-planner "p2/plain-t5" $run prompts/p2.ids $P --threads 5
    STRATA_CPU_PROF=1 STRATA_CPU_UNPACK=0 $E m3-card-planner "p2/plain-t5-nounpack" $run prompts/p2.ids $P --threads 5
done >> "$LOG" 2>&1
say "done"
touch "$N/DONE"
