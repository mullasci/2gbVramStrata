#!/bin/bash
# After post3.sh: the committed engine's profile again (rerun.sh's ran with Qwen3.6's file out of the page cache: CPU
# experts 243 ms a token), after a warm-up run, as post2.sh profiles the earlier binaries.
W=~/2gbvram; N=$W/rerun; B=$W/bin; M2=$W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf
while [ ! -e "$N/POST3-DONE" ] && [ ! -e "$N/STOPPED" ]; do sleep 60; done
[ -e "$N/STOPPED" ] && exit 1
cd "$W" || exit 1
gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor); epb=$(cat /sys/devices/system/cpu/cpu0/power/energy_perf_bias)
[ "$gov" = performance ] && [ "$epb" = 0 ] || { echo "$(date "+%F %T") post4: STOP, $gov $epb" >> "$N/log.txt"; exit 1; }
echo "$(date "+%F %T") post4: warm-up, then the profile of 0070426" >> "$N/log.txt"
(
    exec 9>"$W/bench.lock"; flock 9
    b=0070426
    "$B/strata-fourgbvram.$b" --model "$M2" --tokens "$(cat prompts/p2.ids)" --max-new 64 > "$N/warm-$b.out" 2> "$N/warm-$b.err"
    nvprof --print-gpu-trace --csv --normalized-time-unit us --log-file "$N/trace-$b.csv" \
        "$B/strata-fourgbvram.$b" --model "$M2" --tokens "$(cat prompts/p2.ids)" --max-new 64 > "$N/prof-$b.out" 2> "$N/prof-$b.err"
    TPS=$(grep -o "generated 64 tokens [0-9.]*" "$N/prof-$b.err" | awk '{print $4}')
    SPAN=$(python3 -c "print(round(64 / $TPS * 0.95, 3))")
    { tail -1 "$N/prof-$b.err"; echo "span $SPAN s"; python3 bench/trace_an.py "$N/trace-$b.csv" $SPAN 64; python3 bench/kshape.py "$N/trace-$b.csv" $SPAN; } > "$N/prof-$b.txt" 2>&1
)
echo "$(date "+%F %T") post4: done: $(sed -n 1p "$N/prof-0070426.txt" | cut -c1-90) | $(sed -n 4p "$N/prof-0070426.txt")" >> "$N/log.txt"
touch "$N/POST4-DONE"
