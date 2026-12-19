#!/bin/bash
# m6long.sh - M6 at long contexts: Qwen4 UD-IQ2_XS with --max-context 131072 and the small card's defaults (the
# attention caches in host RAM; with guesses, the draft block and 8,192 of the head's rows on the card), on M5's
# prompts of about 32k, 64k and 120k tokens (bench/2gb/m5/long) with a password asked for at the end. 64 tokens,
# forced: no token ends the reply (--eos-ids of an id the model never writes), so the decode rate is over 64 tokens;
# the answer is the reply's start. With guesses (draft) and without (plain), runs FROM..RUNS (default 1..3).
# Peak VRAM, the engine's RSS peak, the stats line and the answer. Log m6long/log.txt.
set -u
W=~/2gbvram; R=$W/m6/m6long; E=$W/m6/build/strata-fourgbvram
M=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
mkdir -p $R; LOG=$R/log.txt
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG"; }
cd $W/m5
(
    exec 9>"$W/bench.lock"; flock 9
    say "start gov $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
    for run in $(seq ${FROM:-1} ${RUNS:-3}); do
        for n in 32000 64000 120000; do
            for cfg in ${CFGS:-draft plain}; do
                a=""; [ $cfg = plain ] && a="--no-draft"
                d=$R/n$n-$cfg-$run; mkdir -p $d
                nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > $d/vram &
                mon=$!
                /usr/bin/time -v $E --model $M --tokens @long/n$n.ids --max-new 64 --eos-ids 248319 \
                    --max-context 131072 $a > $d/out 2> $d/err
                rc=$?
                kill $mon; wait $mon 2>/dev/null
                peak=$(sort -n $d/vram | tail -1)
                rss=$(grep "Maximum resident" $d/err | awk '{print $NF}')
                line=$(grep -E "^prompt " $d/err)
                ans=$(PYTHONPATH=$W/pylib python3 -c "
import sys,os; sys.path.insert(0,os.path.expanduser('~/2gbvram/2gbVramStrata/tools')); import strata_tokenizer as ST
t=ST.Tokenizer.from_dir(os.path.expanduser('~/2gbvram/tok/qwen36/tokenizer'))
ids=[int(x) for x in open('$d/out').read().replace(',',' ').split()]; print(repr(t.decode(ids[:12])))" 2>&1 | tail -1)
                say "n$n $cfg run $run: exit $rc, peak $peak MiB, RSS $((rss/1024)) MiB | $line | answer $ans"
            done
        done
    done
    say "done"
)
