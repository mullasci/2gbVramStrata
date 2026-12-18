#!/bin/bash
# m3iq.sh - suite m3-iq: decode with M2's engine as this branch builds it before M3's kernels (base, iq/bin/strata-fourgbvram.base),
# with the branch's unpacked IQ2_XS / IQ3_XXS experts (unpack), and the branch with STRATA_CPU_UNPACK=0 (unpack-off).  No settings
# flag: the small card's own.  p1-p3 at --max-new 128, and the 2,541-token prompt plong (base, unpack).  3 rounds, interleaved: every
# test once, then again.  Log: m3iq/log.txt; then m3iq/DONE.
set -u
W=~/2gbvram; N=$W/m3iq; LOG=$N/log.txt
mkdir -p "$N"; rm -f "$N/DONE"
cd "$W" || exit 1
E=bench/ebench.sh
BASE=$W/iq/bin/strata-fourgbvram.base
NEW=$W/iq/bin/strata-fourgbvram.unpack
{
date
for r in 1 2 3; do
    for p in p1 p2 p3; do
        ENGINE=$BASE $E m3-iq "$p/base" $r prompts/$p.ids --max-new 128
        ENGINE=$NEW $E m3-iq "$p/unpack" $r prompts/$p.ids --max-new 128
        STRATA_CPU_UNPACK=0 ENGINE=$NEW $E m3-iq "$p/unpack-off" $r prompts/$p.ids --max-new 128
    done
    ENGINE=$BASE $E m3-iq "plong/base" $r prompts/plong.ids --max-new 128
    ENGINE=$NEW $E m3-iq "plong/unpack" $r prompts/plong.ids --max-new 128
done
grep MHz /proc/cpuinfo | sort | uniq -c | sort -rn | head -3
date
} >> "$LOG" 2>&1
touch "$N/DONE"
