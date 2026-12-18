#!/bin/bash
# night4.sh - after night3.sh (waits for night3/DONE): suite cache, what the expert cache on the card is worth.
# The reserve suite found more experts cached (240 at a 128 MiB reserve, against 111 at 256) slower, and the parity
# suite's runs with every expert on the CPU were slower still, but those also froze the split (--reproducible).  So,
# with the MTP draft (window 2) and the M0 binary, p1..p3:
#   cache-on      as the m1 suite ran (111 experts on the card)
#   cache-frozen  the same with the split frozen (--reproducible), what that flag alone costs
#   cache-off     every routed expert on the CPU (--no-gpu-experts), the split not frozen
# Every test 3 times, each run in its own process, the rounds interleaved.  Log: night4/log.txt; tables:
# night4/results.md; then night4/DONE.
set -u
W=~/2gbvram; N=$W/night4; LOG=$N/log.txt
mkdir -p "$N"; rm -f "$N/DONE" "$N/FAILED"
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
cd "$W" || exit 1
say "waiting for night3.sh"
until [ -f "$W/night3/DONE" ]; do
    pgrep -f "^bash /home/mullasci/2gbvram/bench/night3.sh" > /dev/null || break
    sleep 30
done
E=bench/ebench.sh
DRAFT="--max-context 4096 --prompt-batch 16 --stage-mib 32 --kv q8_0 --window 2"
export ENGINE=$W/bin/strata-fourgbvram.m0
[ -x "$ENGINE" ] || ENGINE=$W/2gbVramStrata/build-sm61/strata-fourgbvram
say "cache: on / frozen / off (engine $ENGINE)"
for run in 1 2 3; do
    for p in p1 p2 p3; do
        $E cache "$p/cache-on" $run prompts/$p.ids --threads 10 --max-new 128 $DRAFT
        $E cache "$p/cache-frozen" $run prompts/$p.ids --threads 10 --max-new 128 $DRAFT --reproducible
        $E cache "$p/cache-off" $run prompts/$p.ids --threads 10 --max-new 128 $DRAFT --no-gpu-experts
    done
done >> "$LOG" 2>&1
{
echo "# cache: the expert cache on the card on, frozen and off (strata-fourgbvram M0, MTP draft window 2, GTX 1050)"
echo
python3 bench/summary.py cache
} > "$N/results.md" 2>> "$LOG"
say "done"
touch "$N/DONE"
