#!/bin/bash
# item 3: the variants of 22 December (i3var.sh, one run each), written for the build as committed.  When they ran, that
# build still copied ahead by default, so "bf16" had no flag and the "sa0" ones had --stage-ahead 0.
cd ~/2gbvram/i3 || exit 1
W=~/2gbvram; A=$W/ag/build/strata-fourgbvram; B=$W/i3/build/strata-fourgbvram
Q36="--model $W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --dense-type q5_k"
export RUNS=1
VARS="ag|$A|
bf16|$B|--stage-ahead 1024
bf16-pb192|$B|--stage-ahead 1024 --prompt-batch 192
sa0|$B|
sa0-c05|$B|--cpu-share 0.5
sa0-c06|$B|--cpu-share 0.6
sa0-c07|$B|--cpu-share 0.7
sa0-c08|$B|--cpu-share 0.8
sa0-c1|$B|--cpu-share 1
sa0-pb192|$B|--prompt-batch 192
sa0-pb256|$B|--prompt-batch 256
q36-ag|$A|$Q36
q36-sa0|$B|$Q36" ./i3var.sh
PROMPT=$W/m5/long/n32000.ids VARS="n32k-ag|$A|
n32k-sa0|$B|
n32k-sa0-c07|$B|--cpu-share 0.7
q36-n32k-ag|$A|$Q36
q36-n32k-sa0|$B|$Q36" ./i3var.sh
