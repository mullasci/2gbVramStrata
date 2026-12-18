#!/bin/bash
# m3x2.sh - suite m3-explore, continued: the thread count with the workers' spin by the clock (1 ms), the MMQ build,
# no settings flag but --threads.  One run each, --max-new 128.  Log: m3x2/log.txt; then DONE.
set -u
W=~/2gbvram; N=$W/m3x2; LOG=$N/log.txt
mkdir -p "$N"; rm -f "$N/DONE"
cd "$W" || exit 1
E=bench/ebench.sh
export ENGINE=$W/2gbVramStrata/build-sm61-mmq/strata-fourgbvram
{
for t in 15 20 8; do
    for p in p1 p2 p3; do
        $E m3-explore "$p/t$t" 1 prompts/$p.ids --max-new 128 --threads $t
    done
done
grep MHz /proc/cpuinfo | sort | uniq -c | sort -rn | head -3
} >> "$LOG" 2>&1
touch "$N/DONE"
