#!/bin/bash
# m5r.sh - M5 with the attention caches in host RAM: Qwen4 UD-IQ2_XS on a 5,068-token prompt (the long prompt's
# question twice), 64 greedy tokens, the caches all on the card (--kv-resident 0) and in RAM with rings of 2048,
# 4096 (the small card's new default, no flag) and 1024 cells; 3 runs each. The tokens of every setting against the
# card's. Log m5r/log.txt.
set -u
W=~/2gbvram; R=$W/m5/m5r; E=$W/m5/build/strata-fourgbvram
M=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
mkdir -p $R; LOG=$R/log.txt
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG"; }
P=${PROMPT:-p5k}; CTX=${CTX:-8192}; NEW=${NEW:-64}
(
    exec 9>"$W/bench.lock"; flock 9
    say "start $P ctx $CTX gov $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
    for run in 1 2 3; do
        for cfg in card ring2048 default ring1024; do
            case $cfg in
                card) a="--kv-resident 0";; ring2048) a="--kv-resident 2048";; default) a="";; ring1024) a="--kv-resident 1024";;
            esac
            d=$R/$P-$cfg-$run; mkdir -p $d
            nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 > $d/vram &
            mon=$!
            $E --model $M --tokens @$W/m5/long/$P.ids --max-new $NEW --no-draft --max-context $CTX $a > $d/out 2> $d/err
            rc=$?
            kill $mon; wait $mon 2>/dev/null
            peak=$(sort -n $d/vram | tail -1)
            line=$(grep -E "^prompt " $d/err)
            same=$(cmp -s $d/out $R/$P-card-1/out && echo same || echo DIFFERENT)
            say "$cfg run $run: exit $rc, peak $peak MiB, tokens vs the card: $same | $line"
        done
    done
    say "done"
)
