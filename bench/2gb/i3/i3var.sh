#!/bin/bash
# item 3: prompt read variants on the 4,096-token prompt (the first of n32000.ids), 1 token out, --max-context 32768.
# VARS: "tag|engine|args" lines; RUNS runs each. Log i3/var.txt; peak VRAM sampled every 200 ms.
set -u
W=~/2gbvram; R=$W/i3; cd $R
M=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
exec 9>"$W/bench.lock"; flock 9
say() { echo "$(date "+%F %T") $*" | tee -a $R/var.txt; }
say "start gov $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) epb $(cat /sys/devices/system/cpu/cpu0/power/energy_perf_bias)"
for run in $(seq 1 ${RUNS:-3}); do
  while IFS='|' read -r tag eng args; do
    [ -z "$tag" ] && continue
    d=$R/var/$tag-$run; mkdir -p $d
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > $d/vram &
    mon=$!
    $eng --model $M --tokens @${PROMPT:-$R/p4k.ids} --max-new ${NEW:-1} --max-context 32768 $args > $d/out 2> $d/err < /dev/null
    rc=$?
    kill $mon; wait $mon 2>/dev/null
    say "$tag run $run: exit $rc, peak $(sort -n $d/vram | tail -1) MiB | $(grep -E '^prompt ' $d/err | cut -c1-80) | out $(head -c 60 $d/out)"
  done <<< "$VARS"
done
say done
