#!/bin/bash
# night7.sh - suite m1-auto: the M1 check.  The engine built with the small card's settings (small_card_settings()),
# run with no settings flag at all, against the best setting measured by hand (suite cache, pN/cache-off: --threads 10
# --max-context 4096 --prompt-batch 16 --stage-mib 32 --kv q8_0 --no-gpu-experts --window 2):
#   pN/auto           no flags: the card's own settings, the model's block guessing ahead
#   pN/auto-nodraft   --no-draft only: the card's settings keep the expert cache without guesses
#   plong/auto        the long prompt, no flags
# Every test 3 times, each run in its own process, the rounds interleaved.  Log: night7/log.txt; then night7/DONE.
set -u
W=~/2gbvram; N=$W/night7; LOG=$N/log.txt
mkdir -p "$N"; rm -f "$N/DONE"
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
cd "$W" || exit 1
E=bench/ebench.sh
export ENGINE=$W/2gbVramStrata/build-sm61/strata-fourgbvram
say "m1-auto (engine $ENGINE)"
for run in 1 2 3; do
    for p in p1 p2 p3; do
        $E m1-auto "$p/auto" $run prompts/$p.ids --max-new 128
        $E m1-auto "$p/auto-nodraft" $run prompts/$p.ids --max-new 128 --no-draft
    done
    $E m1-auto "plong/auto" $run prompts/plong.ids --max-new 64
done >> "$LOG" 2>&1
say "done"
touch "$N/DONE"
