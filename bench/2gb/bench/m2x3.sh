#!/bin/bash
# m2x3.sh - suite m2-explore, continued: how far the prompt batch and the staging buffer go on the MMQ build, and
# Strata's own build at a batch of 256.  One run each, the long prompt, --max-new 8.  Log: m2x3/log.txt; then DONE.
set -u
W=~/2gbvram; N=$W/m2x3; LOG=$N/log.txt
mkdir -p "$N"; rm -f "$N/DONE"
cd "$W" || exit 1
E=bench/ebench.sh
MMQ=$W/2gbVramStrata/build-sm61-mmq/strata-fourgbvram
{
ENGINE=$MMQ $E m2-explore "plong/pb192-mmq" 1 prompts/plong.ids --max-new 8 --prompt-batch 192
ENGINE=$MMQ $E m2-explore "plong/pb384-mmq" 1 prompts/plong.ids --max-new 8 --prompt-batch 384
ENGINE=$MMQ $E m2-explore "plong/pb512-mmq" 1 prompts/plong.ids --max-new 8 --prompt-batch 512
ENGINE=$MMQ $E m2-explore "plong/pb256-s64-mmq" 1 prompts/plong.ids --max-new 8 --prompt-batch 256 --stage-mib 64
ENGINE=$MMQ $E m2-explore "plong/pb256-s128-mmq" 1 prompts/plong.ids --max-new 8 --prompt-batch 256 --stage-mib 128
ENGINE=$W/bin/strata-fourgbvram.m1 $E m2-explore "plong/pb256" 1 prompts/plong.ids --max-new 8 --prompt-batch 256
} >> "$LOG" 2>&1
touch "$N/DONE"
