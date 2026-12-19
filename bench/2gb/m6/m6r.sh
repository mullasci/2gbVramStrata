#!/bin/bash
# m6r.sh - M6, Qwen4's draft block (blk.40): p1, p2, p3 with 128 greedy tokens, plain (--no-draft) and with
# guesses (the small card's default, windows of 2), RUNS runs each. Tokens with guesses against plain decoding's,
# and how many guesses were right. CFGS picks the settings: plain, draft (STRATA_MTP_HNORM=stream, the default),
# whole (STRATA_MTP_HNORM=whole). MODEL picks the size, EXTRA adds flags (the larger sizes: --dense-type q5_k), WARM=1
# reads the model into the page cache first with an untimed run. Log m6r/log.txt.
set -u
W=~/2gbvram; R=$W/m6/m6r; E=${ENGINE:-$W/m6/build/strata-fourgbvram}
Q=${MODEL:-UD-IQ2_XS}; M=$W/models/Qwen4-35B-A3B-$Q-00001-of-00002.gguf
mkdir -p $R; LOG=$R/log.txt
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG"; }
RUNS=${RUNS:-1}; CFGS=${CFGS:-plain draft whole}; NEW=${NEW:-128}; EXTRA=${EXTRA:-}
(
    exec 9>"$W/bench.lock"; flock 9
    say "start $Q runs $RUNS cfgs '$CFGS' extra '$EXTRA' gov $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
    [ "${WARM:-0}" = 1 ] && $E --model $M --tokens @$W/m5/p2.ids --max-new 16 --no-draft $EXTRA > /dev/null 2>&1
    for run in $(seq 1 $RUNS); do
        for p in p1 p2 p3; do
            for cfg in $CFGS; do
                case $cfg in
                    plain) a="--no-draft"; h=stream;; draft) a=""; h=stream;; whole) a=""; h=whole;;
                esac
                d=$R/$Q-$p-$cfg-$run; mkdir -p $d
                nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 > $d/vram &
                mon=$!
                STRATA_MTP_HNORM=$h $E --model $M --tokens @$W/m5/$p.ids --max-new $NEW $EXTRA $a > $d/out 2> $d/err
                rc=$?
                kill $mon; wait $mon 2>/dev/null
                peak=$(sort -n $d/vram | tail -1)
                line=$(grep -E "^prompt " $d/err)
                same=-
                [ $cfg != plain ] && [ -s $R/$Q-$p-plain-$run/out ] && same=$(cmp -s $d/out $R/$Q-$p-plain-$run/out && echo same || echo DIFFERENT)
                say "$Q $p $cfg run $run: exit $rc, peak $peak MiB, tokens vs plain: $same | $line"
            done
        done
    done
    say "done"
)
