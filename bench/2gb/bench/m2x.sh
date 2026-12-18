#!/bin/bash
# m2x.sh - suite m2-explore: one run each (exploration, not for the report's comparisons), the long prompt with the
# engine as committed (M1) and the flags of the read that goes a layer at a time: a prompt batch of at least 32 rows
# and a staging buffer that a read widens (--stage-read-mib).  --max-new 8.  Log: m2x/log.txt; then m2x/DONE.
set -u
W=~/2gbvram; N=$W/m2x; LOG=$N/log.txt
mkdir -p "$N"; rm -f "$N/DONE"
cd "$W" || exit 1
E=bench/ebench.sh
export ENGINE=$W/bin/strata-fourgbvram.m1
{
$E m2-explore "plong/auto" 1 prompts/plong.ids --max-new 8
$E m2-explore "plong/pb32-read256" 1 prompts/plong.ids --max-new 8 --prompt-batch 32 --stage-read-mib 256
$E m2-explore "plong/pb64-read256" 1 prompts/plong.ids --max-new 8 --prompt-batch 64 --stage-read-mib 256
$E m2-explore "plong/pb128-read256" 1 prompts/plong.ids --max-new 8 --prompt-batch 128 --stage-read-mib 256
$E m2-explore "plong/pb32-read256-ring" 1 prompts/plong.ids --max-new 8 --prompt-batch 32 --stage-read-mib 256 --stage-ring 1
$E m2-explore "plong/pb32-s128" 1 prompts/plong.ids --max-new 8 --prompt-batch 32 --stage-mib 128
} >> "$LOG" 2>&1
touch "$N/DONE"
