#!/bin/bash
# After post4.sh: the Pascal kernels' benches with the card warm. rerun.sh's ran pascal_mmvq_parity right after a CPU-only
# bench, and its first cases (the T=1 rows) ran 2-33% slower than the same binary on 16 December, its later ones the same:
# the card's clock coming up.  One run first, not kept, then 3 back to back, each bench; the card's clocks logged.
W=~/2gbvram; N=$W/rerun; S=$W/2gbVramStrata/build-sm61
while [ ! -e "$N/POST4-DONE" ] && [ ! -e "$N/STOPPED" ]; do sleep 60; done
[ -e "$N/STOPPED" ] && exit 1
cd "$W" || exit 1
echo "$(date "+%F %T") post5: the Pascal benches with the card warm" >> "$N/log.txt"
(
    exec 9>"$W/bench.lock"; flock 9
    "$S/pascal_mmvq_parity" --bench > /dev/null 2>&1
    for r in 1 2 3; do
        nvidia-smi --query-gpu=temperature.gpu,clocks.sm,clocks.mem,pstate --format=csv,noheader > "$N/bench-mmvq-warm-r$r.log"
        "$S/pascal_mmvq_parity" --bench >> "$N/bench-mmvq-warm-r$r.log" 2>&1
    done
    "$S/fourgbvram_pascal_launches_test" --bench > /dev/null 2>&1
    for r in 1 2 3; do
        nvidia-smi --query-gpu=temperature.gpu,clocks.sm,clocks.mem,pstate --format=csv,noheader > "$N/bench-launches-warm-r$r.log"
        "$S/fourgbvram_pascal_launches_test" --bench >> "$N/bench-launches-warm-r$r.log" 2>&1
    done
)
echo "$(date "+%F %T") post5: done" >> "$N/log.txt"
touch "$N/POST5-DONE"
