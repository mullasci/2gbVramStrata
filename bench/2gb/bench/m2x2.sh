#!/bin/bash
# m2x2.sh - suite m2-explore, continued: the engine built with llama.cpp's MMQ (-DSTRATA_FOURGBVRAM_MMQ=ON, dp4a on
# Pascal) in place of Strata's own prompt products, which on a card before Volta dequantize each matrix to halves
# for cuBLAS.  One run each, the long prompt, --max-new 8.  Log: m2x2/log.txt; then m2x2/DONE.
set -u
W=~/2gbvram; N=$W/m2x2; LOG=$N/log.txt
mkdir -p "$N"; rm -f "$N/DONE"
cd "$W" || exit 1
E=bench/ebench.sh
export ENGINE=$W/2gbVramStrata/build-sm61-mmq/strata-fourgbvram
{
$E m2-explore "plong/auto-mmq" 1 prompts/plong.ids --max-new 8
$E m2-explore "plong/pb64-read256-mmq" 1 prompts/plong.ids --max-new 8 --prompt-batch 64 --stage-read-mib 256
$E m2-explore "plong/pb128-read256-mmq" 1 prompts/plong.ids --max-new 8 --prompt-batch 128 --stage-read-mib 256
$E m2-explore "plong/pb32-read256-mmq" 1 prompts/plong.ids --max-new 8 --prompt-batch 32 --stage-read-mib 256
$E m2-explore "plong/pb256-mmq" 1 prompts/plong.ids --max-new 8 --prompt-batch 256
} >> "$LOG" 2>&1
touch "$N/DONE"
