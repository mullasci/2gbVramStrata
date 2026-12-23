#!/bin/bash
# item 3: the 2,541-token prompt (plong) with the new build, and Qwen4's with the old one too (no run of it with the
# draft was recorded); 64 tokens; 3 interleaved rounds after a warm-up of each model.  Suite i3-plong in bench.db.
set -u
W=~/2gbvram; N=$W/i3/build/strata-fourgbvram; O=$W/ag/build/strata-fourgbvram; Q=$W/models
Q4=$Q/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf; P4=$W/m5/long/plong.ids
[ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)" = performance ] || { echo "governor"; exit 1; }
run() { ENGINE=$1 MODEL=$2 $W/bench/ebench.sh i3-plong "$3" "$4" "$5" --max-new 64 "${@:6}"; }
for m in 1 2 3; do
    for r in 0 1 2 3; do   # a model's rounds together, the first (r = 0) its warm-up, not recorded
        if [ $r = 0 ]; then
            case $m in 1) f=$Q/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf;; 2) f=$Q/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf;; 3) f=$Q4;; esac
            ( flock 9; $N --model $f --tokens @$W/prompts/p2.ids --max-new 16 > /dev/null 2>&1 ) 9<>$W/bench.lock; continue
        fi
        case $m in
            1) run $N $Q/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf plong/q2-new $r $W/prompts/plong.ids;;
            2) run $N $Q/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf plong/q4km-q5k-new $r $W/prompts/plong.ids --dense-type q5_k;;
            3) run $N $Q4 plong/q4-iq2xs-new $r $P4; run $O $Q4 plong/q4-iq2xs-old $r $P4;;
        esac
    done
done
echo "done $(date +%T)"
