#!/bin/bash
# m3x.sh - suite m3-explore: decode on the short prompts with the workers' idle spin set by STRATA_SPIN_US (80: about
# what 20,000 pause instructions last on this Broadwell; 1000 the new default; 3000), the MMQ build with no flags.
# One run each, --max-new 128.  Log: m3x/log.txt; then DONE.
set -u
W=~/2gbvram; N=$W/m3x; LOG=$N/log.txt
mkdir -p "$N"; rm -f "$N/DONE"
cd "$W" || exit 1
E=bench/ebench.sh
export ENGINE=$W/2gbVramStrata/build-sm61-mmq/strata-fourgbvram
{
for us in 80 1000 3000; do
    for p in p1 p2 p3; do
        STRATA_SPIN_US=$us $E m3-explore "$p/spin$us" 1 prompts/$p.ids --max-new 128
    done
done
} >> "$LOG" 2>&1
touch "$N/DONE"
