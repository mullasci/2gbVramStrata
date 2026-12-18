#!/bin/bash
# night16.sh - after m5f.sh g: Qwen4 head rows x prompt batch, one run each (suite m5-grid-*), then M4 gate run 3
W=~/2gbvram; N=$W/m5
while [ ! -f $N/DONE_F-g ]; do sleep 10; done
cp $W/2gbVramStrata/build-sm61-mmq/strata-fourgbvram $W/bin/strata-fourgbvram.m5-g
E=$W/bin/strata-fourgbvram.m5-g
export RUNS=1
$W/bench/m5s.sh m5-grid-h64k-pb64 $E --no-draft --no-gpu-experts --head-rows 65536 --prompt-batch 64
$W/bench/m5s.sh m5-grid-h32k-pb384 $E --no-draft --no-gpu-experts --head-rows 32768
$W/bench/m5s.sh m5-grid-h96k-pb128 $E --no-draft --no-gpu-experts --head-rows 98304 --prompt-batch 128
$W/bench/m5s.sh m5-grid-h64k-pb128 $E --no-draft --no-gpu-experts --head-rows 65536 --prompt-batch 128
touch $N/DONE_GRID
$W/bench/gate3.sh > $W/gate/nohup3.txt 2>&1
