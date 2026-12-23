#!/bin/bash
# tlsweep.sh - the gate's tool_loop prompt alone, through serve/server.py as gate.sh asks it, at fixed CPU shares of a
# prompt read (--cpu-share 0 to 1) and the timed share (--cpu-share -1, 3 server processes), for each Qwen3.6 variant.
# One attempt a server: its next ones would take the prompt from the server's cache.  Engine: the committed one with
# the fixed share (bin/strata-fourgbvram.way-fix).  Results tlsweep/<name>-<share>[-<n>].json; suite tl-sweep in bench.db.
set -u
W=~/2gbvram; G=$W/tlsweep; LOG=$G/log.txt; R=$W/2gbVramStrata
mkdir -p "$G"; rm -f "$G/DONE"
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
export PYTHONPATH=$W/pylib
E=$W/bin/strata-fourgbvram.way-fix
PORT=8096
CPU=/sys/devices/system/cpu/cpu0
one() {   # one NAME MODEL SHARE TAG ENGINE-ARGS...
    local name=$1 model=$2 share=$3 tag=$4; shift 4
    local id=$name-$tag
    if [ "$(cat $CPU/cpufreq/scaling_governor)" != performance ] || [ "$(cat $CPU/power/energy_perf_bias)" != 0 ]; then
        say "STOP: the governor or the bias changed"; exit 1
    fi
    python3 - "$G/$id.cfg.json" "$E" "$model" "$name" "$G/$id.engine.log" "$PORT" "$@" --cpu-share "$share" <<'PY'
import json, os, sys
cfg, exe, model, name, log, port, *extra = sys.argv[1:]
json.dump({"exe": exe, "args": ["--model", model, "--max-context", "24576", "--threads", "10"] + extra,
           "cwd": os.path.expanduser("~/2gbvram/2gbVramStrata"), "tokenizer": os.path.expanduser("~/2gbvram/tok/qwen36/tokenizer"),
           "model_name": name, "display_name": name, "log": log, "port": int(port)}, open(cfg, "w"), indent=1)
PY
    (
        exec 9>"$W/bench.lock"; flock 9
        cd "$R" || exit 1
        setsid python3 -m serve.server --engine strata --config "$G/$id.cfg.json" --port $PORT > "$G/$id.server.log" 2>&1 < /dev/null &
        local srv=$! up=0
        for _ in $(seq 1 180); do
            if curl -s -m 5 "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; then up=1; break; fi
            kill -0 $srv 2>/dev/null || break
            sleep 2
        done
        if [ $up = 1 ]; then
            python3 bench/quality/run.py --model "$name" --port $PORT --repeat 1 --only tool_loop --out "$G/$id.json" > "$G/$id.txt" 2>&1
            say "$id: $(grep -E "tool_loop" "$G/$id.txt" | head -1 | cut -c1-150)"
        else
            say "$id: the server did not come up; $(tail -2 "$G/$id.server.log" | tr '\n' ' ' | cut -c1-300)"
        fi
        kill -TERM -- -$srv 2>/dev/null; sleep 5; kill -KILL -- -$srv 2>/dev/null
        wait $srv 2>/dev/null
        for _ in $(seq 1 30); do
            [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 100 ] && break; sleep 2
        done
    )
    python3 - "$G/$id.json" "$name" "$model" "$share" "$tag" <<'PY'
import json, os, subprocess, sys
path, name, model, share, tag = sys.argv[1:]
if not os.path.exists(path):
    sys.exit(0)
d = json.load(open(path))
for row in d["rows"]:
    for i, a in enumerate(row["attempts"], 1):
        u = a.get("usage") or {}
        rec = {"suite": "tl-sweep", "tool": "strata-fourgbvram", "test": f"{row['id']}/share{tag}", "run": i,
               "exit": 0 if a["pass"] else 1, "model": os.path.basename(model), "args": f"--cpu-share {share}",
               "governor": open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip(),
               "wall_ms": int(a["seconds"] * 1000), "n_prompt": u.get("prompt_tokens"), "n_gen": u.get("completion_tokens"),
               "variant": name, "pass": a["pass"], "reasoning_chars": a["reasoning_chars"], "answer": a["answer"][:400]}
        subprocess.run(["python3", os.path.expanduser("~/2gbvram/bench/record.py")], input=json.dumps(rec), text=True, check=True)
PY
}
M2=$W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf; M3=$W/models/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf; M4=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
sweep() {   # sweep NAME MODEL ENGINE-ARGS...
    local name=$1 model=$2; shift 2
    for s in 0 0.25 0.5 0.6 0.65 0.7 0.75 0.9 1; do one "$name" "$model" "$s" "$s" "$@"; done
    for n in 1 2 3; do one "$name" "$model" -1 "timed-$n" "$@"; done
}
say "start"
sweep q4km-q5k "$M4" --dense-type q5_k
sweep q3km-q5k "$M3" --dense-type q5_k
sweep q2kxl "$M2"
say "all done"
touch "$G/DONE"
