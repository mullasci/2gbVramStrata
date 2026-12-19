#!/bin/bash
# m5long.sh - M5 at long contexts: Qwen4 UD-IQ2_XS with --max-context 131072 and the small card's default (the
# attention caches in host RAM, the last 4096 cells on the card), on prompts of about 32k, 64k and 120k tokens of the
# engine's source with a password put in at a tenth of the way and asked for at the end (mklong.py). 64 greedy tokens.
# RUNS rounds (default 1). Peak VRAM, the engine's RSS peak, the stats line and the answer. Log m5long/log.txt.
set -u
W=~/2gbvram; R=$W/m5/m5long; E=$W/m5/build/strata-fourgbvram
M=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
mkdir -p $R; LOG=$R/log.txt
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG"; }
cd $W/m5
for n in 32000 64000 120000; do
    [ -f long/n$n.ids ] || PYTHONPATH=$W/pylib python3 mklong.py $n long/n$n.ids >> "$LOG"
done
(
    exec 9>"$W/bench.lock"; flock 9
    say "start gov $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
    for run in $(seq ${FROM:-1} ${RUNS:-1}); do
        for n in 32000 64000 120000; do
            d=$R/n$n-$run; mkdir -p $d
            nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > $d/vram &
            mon=$!
            /usr/bin/time -v $E --model $M --tokens @long/n$n.ids --max-new 64 --no-draft --max-context 131072 \
                > $d/out 2> $d/err
            rc=$?
            kill $mon; wait $mon 2>/dev/null
            peak=$(sort -n $d/vram | tail -1)
            rss=$(grep "Maximum resident" $d/err | awk '{print $NF}')
            line=$(grep -E "^prompt " $d/err)
            ans=$(PYTHONPATH=$W/pylib python3 -c "
import sys,os; sys.path.insert(0,os.path.expanduser('~/2gbvram/2gbVramStrata/tools')); import strata_tokenizer as ST
t=ST.Tokenizer.from_dir(os.path.expanduser('~/2gbvram/tok/qwen36/tokenizer'))
ids=[int(x) for x in open('$d/out').read().replace(',',' ').split()]; print(repr(t.decode(ids))[:120])" 2>&1 | tail -1)
            say "n$n run $run: exit $rc, peak $peak MiB, RSS $((rss/1024)) MiB | $line | answer $ans"
        done
    done
    say "done"
)
