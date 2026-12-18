#!/bin/bash
# m2x4.sh - suite m2-explore, continued: a prompt near the default context of 8,192 tokens (plong3: the long prompt's
# ids three times over, 7,623 tokens; a stress test of VRAM, not a real conversation), MMQ build, prompt batches of
# 256 and 384 with the 32 MiB staging buffer.  One run each, --max-new 8.  Log: m2x4/log.txt; then DONE.
set -u
W=~/2gbvram; N=$W/m2x4; LOG=$N/log.txt
mkdir -p "$N"; rm -f "$N/DONE"
cd "$W" || exit 1
python3 -c "import sys; t=open('prompts/plong.ids').read().strip(); open('prompts/plong3.ids','w').write(','.join([t]*3))"
E=bench/ebench.sh
MMQ=$W/2gbVramStrata/build-sm61-mmq/strata-fourgbvram
{
ENGINE=$MMQ $E m2-explore "plong3/pb256-mmq" 1 prompts/plong3.ids --max-new 8 --prompt-batch 256
ENGINE=$MMQ $E m2-explore "plong3/pb384-mmq" 1 prompts/plong3.ids --max-new 8 --prompt-batch 384
} >> "$LOG" 2>&1
touch "$N/DONE"
