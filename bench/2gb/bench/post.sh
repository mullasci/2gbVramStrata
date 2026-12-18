#!/bin/bash
# After rerun.sh: quant_bench (section 10's one-row kernels, one thread, DRAM and L2), 3 runs, each its own process.
W=~/2gbvram; N=$W/rerun
while [ ! -e "$N/DONE" ] && [ ! -e "$N/STOPPED" ]; do sleep 60; done
[ -e "$N/STOPPED" ] && exit 1
cd "$W" || exit 1
echo "$(date "+%F %T") post: quant_bench x3" >> "$N/log.txt"
(
    exec 9>"$W/bench.lock"; flock 9
    for r in 1 2 3; do "$W/iq/build-mmq/quant_bench" > "$N/qbench-r$r.txt" 2>&1; done
)
echo "$(date "+%F %T") post: done" >> "$N/log.txt"
touch "$N/POST-DONE"
