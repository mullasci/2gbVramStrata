#!/bin/bash
# m7r.sh - the head ring's check: p1-p3 (128 tokens) and c1-c3 (coding prompts of 3,940 tokens, 256 tokens),
# s1 (upstream's speed prompt, 128 tokens), each CFGS config RUNS times; the answer's ids compared with plain greedy's (cmp), guesses right from the engine's line.
set -u
W=~/2gbvram; E=${E:-$W/m7/build/strata-fourgbvram}; R=${R:-$W/m7/m7r}; mkdir -p $R; LOG=$R/log.txt
M=${MODEL:-$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf}
RUNS=${RUNS:-3}; CFGS=${CFGS:-plain ring0 ring}; PROMPTS=${PROMPTS:-p1 p2 p3 c1 c2 c3}
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG"; }
flags() { case $1 in plain) echo --no-draft;; ring0) echo --head-ring 0;; ring) echo;; ring1k) echo --head-ring 1024;; esac; }
(
exec 9>"$W/bench.lock"; flock 9
say "start $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) $E"
$E --model $M --tokens @$W/m5/p2.ids --max-new 16 > /dev/null 2>&1   # untimed warm-up
for p in $PROMPTS; do
    ids=$W/m5/$p.ids; n=128; case $p in c*) ids=$W/m7/$p.ids; n=256;; s*) ids=$W/m7/$p.ids; n=128;; esac
    for run in $(seq 1 $RUNS); do
        for c in $CFGS; do
            d=$R/$p-$c-$run; mkdir -p $d
            $E --model $M --tokens @$ids --max-new $n $(flags $c) > $d/out 2> $d/err; rc=$?
            same=-; [ -f $R/$p-plain-1/out ] && { cmp -s $d/out $R/$p-plain-1/out && same=same || same=DIFF; }
            say "$p $c run $run: exit $rc, $same as plain | $(grep -E "^prompt " $d/err | cut -c1-120) | $(grep -o "[0-9]* of [0-9]* guessed tokens right" $d/err)"
        done
    done
done
say done
)
