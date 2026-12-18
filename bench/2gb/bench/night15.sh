#!/bin/bash
# night15.sh - after M5 parity: Qwen4 speed with 131072 head rows on the card, then M4 gate runs 2 and 3
W=~/2gbvram
$W/bench/m5s.sh m5-q4-h131k $W/bin/strata-fourgbvram.m5-f --no-draft --no-gpu-experts --head-rows 131072
$W/bench/gate2.sh > $W/gate/nohup2.txt 2>&1
