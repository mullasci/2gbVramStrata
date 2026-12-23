#!/bin/bash
# After post2.sh: rerun.sh's m5-grid-h32k-pb384 passed no --prompt-batch, so the committed engine took Qwen4's own
# batches of 128 (its log says so): relabel those rows m5-grid-h32k-pb128 (database, runs.jsonl, m5/ directories), then
# run 32,768 head rows with batches of 384 as the first grid did, 3 runs.
W=~/2gbvram; N=$W/rerun; Z=$W/bin/strata-fourgbvram.0070426
while [ ! -e "$N/POST2-DONE" ] && [ ! -e "$N/STOPPED" ]; do sleep 60; done
[ -e "$N/STOPPED" ] && exit 1
cd "$W" || exit 1
gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor); epb=$(cat /sys/devices/system/cpu/cpu0/power/energy_perf_bias)
[ "$gov" = performance ] && [ "$epb" = 0 ] || { echo "$(date "+%F %T") post3: STOP, $gov $epb" >> "$N/log.txt"; exit 1; }
echo "$(date "+%F %T") post3: relabel m5-grid-h32k-pb384 as -pb128, then the grid's 32,768 rows with batches of 384" >> "$N/log.txt"
(
    exec 9>"$W/bench.lock"; flock 9
    python3 - <<'PY'
import json, os, sqlite3
c = sqlite3.connect(os.path.expanduser("~/2gbvram/results/bench.db"))
n = c.execute("UPDATE runs SET suite = 'm5-grid-h32k-pb128' WHERE suite = 'm5-grid-h32k-pb384'").rowcount
c.commit()
p = os.path.expanduser("~/2gbvram/results/runs.jsonl")
lines = open(p).read().splitlines()
out, m = [], 0
for l in lines:
    r = json.loads(l)
    if r.get("suite") == "m5-grid-h32k-pb384":
        r["suite"] = "m5-grid-h32k-pb128"; m += 1
        l = json.dumps(r)
    out.append(l)
open(p, "w").write("\n".join(out) + "\n")
print(f"post3: {n} rows and {m} jsonl lines relabelled")
PY
    for d in m5/m5-grid-h32k-pb384-*; do [ -d "$d" ] && mv "$d" "${d/pb384/pb128}"; done
    for f in results/raw/m5-grid-h32k-pb384*; do [ -e "$f" ] && mv "$f" "${f/pb384/pb128}"; done
) >> "$N/log.txt" 2>&1
RUNS=3 bench/m5s.sh m5-grid-h32k-pb384 "$Z" --no-draft --no-gpu-experts --head-rows 32768 --prompt-batch 384 >> "$N/log.txt" 2>&1
python3 bench/summary.py fa fa-ub512 threads threads-low m1 parity reserve cache m1-auto m1-final m2-explore m2-final \
    m3-explore m3-iq m3-final m3-planner m4c-explore m3-card m3-card-planner m3-card-final m3-card-final-planner \
    m3-card2 m3-card2-planner m4-explore clock2 > "$N/results.md" 2>> "$N/log.txt"
echo "$(date "+%F %T") post3: done" >> "$N/log.txt"
touch "$N/POST3-DONE"
