#!/bin/bash
# item 3: the prompt read before and after, on M5's long prompts (bench/2gb/m5/long, a password asked for at the end)
# and the first 4,096 tokens of the 32k one; --max-context 131072, the small card's own settings (with guesses),
# then 64 tokens forced (--eos-ids of an id the model never writes). Lines of PLAN: "tag|engine|model args|prompt|runs".
# Peak VRAM, RSS peak, the stats line and the answer's start. Log i3/long/log.txt. bench.lock is taken a run at a time.
set -u
W=~/2gbvram; R=$W/i3/long; mkdir -p $R; LOG=$R/log.txt
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG"; }
exec 9>"$W/bench.lock"
busy() { awk '{ print $2 + $3 + $4; exit }' /proc/stat; }   # the CPU time of everything on the machine so far, in 1/100 s
say "start gov $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) epb $(cat /sys/devices/system/cpu/cpu0/power/energy_perf_bias)"
while IFS='|' read -r tag eng margs prompt runs; do
    [ -z "$tag" ] && continue
    for run in $(seq 1 $runs); do
        d=$R/$tag-$run; mkdir -p $d; flock 9
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > $d/vram &
        mon=$!; c0=$(busy)
        /usr/bin/time -v $eng $margs --tokens @$prompt --max-new 64 --eos-ids 248319 --max-context 131072 \
            > $d/out 2> $d/err < /dev/null
        rc=$?; echo "CPU time of the whole machine (1/100 s): $(( $(busy) - c0 ))" >> $d/err
        kill $mon; wait $mon 2>/dev/null; flock -u 9
        rss=$(grep "Maximum resident" $d/err | awk '{print $NF}')
        ans=$(PYTHONPATH=$W/pylib python3 -c "
import sys,os; sys.path.insert(0,os.path.expanduser('~/2gbvram/2gbVramStrata/tools')); import strata_tokenizer as ST
t=ST.Tokenizer.from_dir(os.path.expanduser('~/2gbvram/tok/qwen36/tokenizer'))
ids=[int(x) for x in open('$d/out').read().replace(',',' ').split()]; print(repr(t.decode(ids[:12])))" 2>&1 | tail -1)
        say "$tag run $run: exit $rc, peak $(sort -n $d/vram | tail -1) MiB, RSS $((rss/1024)) MiB | $(grep -E '^prompt ' $d/err | cut -c1-90) | answer $ans"
    done
done <<< "$PLAN"
say done
