#!/bin/bash
# m4g.sh - after m4f.sh: decoding without the draft on the 2 GB card, where its own settings keep an expert cache whose
# uploads are timed (vram_ahead(), the miss split): the default against every expert on the CPU (--no-gpu-experts) and
# a frozen cache (--expert-swaps 0), p1-p3 and the long prompt, 3 runs each, Qwen3.6 UD-Q2_K_XL and UD-Q4_K_M q5_k.
# Suite m4-nodraft; the answers' hashes say which settings give the same answer every run.  Log m4f/log.txt.
set -u
W=~/2gbvram; N=$W/m4f; LOG=$N/log.txt
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
until [ -e "$N/DONE" ]; do sleep 60; done
CPU=/sys/devices/system/cpu/cpu0
[ "$(cat $CPU/cpufreq/scaling_governor)" = performance ] && [ "$(cat $CPU/power/energy_perf_bias)" = 0 ] || { say "m4g STOP: governor or bias"; exit 1; }
E=$W/bin/strata-fourgbvram.way-fix; EB=bench/ebench.sh
cd "$W" || exit 1
say "m4g: m4-nodraft"
for m in Q2_K_XL Q4_K_M; do
    M=$W/models/Qwen3.6-35B-A3B-UD-$m.gguf; t=$(echo $m | tr 'A-Z' 'a-z' | tr -d '_'); X=""; [ $m = Q4_K_M ] && X="--dense-type q5_k"
    ENGINE=$E MODEL=$M $EB warmup "p2/$t-nodraft" 1 prompts/p2.ids --max-new 128 --no-draft $X >> "$LOG" 2>&1
    for run in 1 2 3; do
        for p in p1 p2 p3 plong; do
            n=128; [ $p = plong ] && n=64
            ENGINE=$E MODEL=$M $EB m4-nodraft "$p/$t-cache" $run prompts/$p.ids --max-new $n --no-draft $X
            ENGINE=$E MODEL=$M $EB m4-nodraft "$p/$t-cpu" $run prompts/$p.ids --max-new $n --no-draft --no-gpu-experts $X
            ENGINE=$E MODEL=$M $EB m4-nodraft "$p/$t-frozen" $run prompts/$p.ids --max-new $n --no-draft --expert-swaps 0 $X
        done
    done >> "$LOG" 2>&1
done
say "m4g done"
touch "$N/DONE_G"
