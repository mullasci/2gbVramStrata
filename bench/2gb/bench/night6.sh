#!/bin/bash
# night6.sh - suite cache, continued: with every routed expert on the CPU (--no-gpu-experts) the MTP draft decoded
# 12-19% faster than with 111 experts cached on the card.  So, on the M0 binary, 10 threads, every expert on the CPU:
#   pN/no-draft-off   no draft (window 1): the draft's gain with no cache on either side
#   pN/draft-w3-off   the draft at window 3, in the VRAM the cache left (window 2 was what fit beside the cache)
#   plong/draft-w2-off  the long prompt, prompt batch 16
# Every test 3 times, each run in its own process, the rounds interleaved.  Log: night6/log.txt; then night6/DONE.
set -u
W=~/2gbvram; N=$W/night6; LOG=$N/log.txt
mkdir -p "$N"; rm -f "$N/DONE"
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
cd "$W" || exit 1
E=bench/ebench.sh
ENG="--max-context 4096 --prompt-batch 16 --stage-mib 32 --kv q8_0 --no-gpu-experts"
export ENGINE=$W/bin/strata-fourgbvram.m0
say "cache, continued (engine $ENGINE)"
for run in 1 2 3; do
    for p in p1 p2 p3; do
        $E cache "$p/no-draft-off" $run prompts/$p.ids --threads 10 --max-new 128 $ENG --no-draft --window 1
        $E cache "$p/draft-w3-off" $run prompts/$p.ids --threads 10 --max-new 128 $ENG --window 3
    done
    $E cache "plong/draft-w2-off" $run prompts/plong.ids --threads 10 --max-new 64 $ENG --window 2
done >> "$LOG" 2>&1
say "done"
touch "$N/DONE"
