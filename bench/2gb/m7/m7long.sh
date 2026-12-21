#!/bin/bash
# m7long.sh - the head ring at long contexts: Qwen4 UD-IQ2_XS with --max-context 131072 and the small card's defaults,
# on coding prompts of about 32k, 64k and 120k tokens (mkagent.py: the engine's sources, then a task to rewrite one of
# them). 256 tokens, forced (--eos-ids of an id the model never writes). plain: no guesses; ring0: guesses from the
# head's first 8,192 rows (--head-ring 0, M6); ring: the default ring. Runs FROM..RUNS (default 1..3), each run every
# length and config. The answer's ids compared with the same run's plain one; peak VRAM, RSS, the stats line.
set -u
W=~/2gbvram; R=$W/m7/m7long; E=${E:-$W/m7/build/strata-fourgbvram}
M=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
mkdir -p $R; LOG=$R/log.txt
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG"; }
flags() { case $1 in plain) echo --no-draft;; ring0) echo --head-ring 0;; ring) echo;; esac; }
(
    exec 9>"$W/bench.lock"; flock 9
    say "start gov $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) $E"
    for run in $(seq ${FROM:-1} ${RUNS:-3}); do
        for n in ${LENS:-32000 64000 120000}; do
            for cfg in ${CFGS:-plain ring0 ring}; do
                d=$R/a$n-$cfg-$run; mkdir -p $d
                nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > $d/vram &
                mon=$!
                /usr/bin/time -v $E --model $M --tokens @$W/m7/a$n.ids --max-new 256 --eos-ids 248319 \
                    --max-context 131072 $(flags $cfg) > $d/out 2> $d/err
                rc=$?
                kill $mon; wait $mon 2>/dev/null
                peak=$(sort -n $d/vram | tail -1)
                rss=$(grep "Maximum resident" $d/err | awk '{print $NF}')
                same=-; [ -f $R/a$n-plain-$run/out ] && { cmp -s $d/out $R/a$n-plain-$run/out && same=same || same=DIFF; }
                say "a$n $cfg run $run: exit $rc, $same as plain, peak $peak MiB, RSS $((rss/1024)) MiB | $(grep -E "^prompt " $d/err)"
            done
        done
    done
    say "done"
)
