#!/bin/bash
# gate-fix.sh - gate.sh again with the committed engine and its fixed CPU share of a prompt read (bbead542, built as
# bin/strata-fourgbvram.way-fix): the 22 prompts, --repeat 3, each Qwen3.6 variant; results in gate-fix/, suite m4-gate-fix.
# One prompt (code_runs) exec()s the model's Python in run.py's process, as the gate is written to.
# Results: gate/<name>.json (run.py's), gate/<name>.server.log; one row per attempt in bench.db (suite m4-gate).
# Log gate/log.txt; then gate/DONE.
set -u
W=~/2gbvram; G=$W/gate-fix; LOG=$G/log.txt; R=$W/2gbVramStrata
mkdir -p "$G"; rm -f "$G/DONE"
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
export PYTHONPATH=$W/pylib
E=$W/bin/strata-fourgbvram.way-fix
PORT=8095

gate() {   # gate NAME MODEL ENGINE-ARGS...
    local name=$1 model=$2; shift 2
    python3 - "$G/$name.cfg.json" "$E" "$model" "$name" "$@" <<'EOF'
import json, os, sys
cfg, exe, model, name, *extra = sys.argv[1:]
args = ["--model", model, "--max-context", "24576", "--threads", "10"] + extra
json.dump({"exe": exe, "args": args, "cwd": os.path.expanduser("~/2gbvram/2gbVramStrata"),
           "tokenizer": os.path.expanduser("~/2gbvram/tok/qwen36/tokenizer"), "model_name": name,
           "display_name": name, "log": os.path.expanduser(f"~/2gbvram/gate-fix/{name}.engine.log"), "port": 8095},
          open(cfg, "w"), indent=1)
EOF
    (
        exec 9>"$W/bench.lock"; flock 9
        cd "$R" || exit 1
        say "$name: server starting ($(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor))"
        setsid python3 -m serve.server --engine strata --config "$G/$name.cfg.json" --port $PORT \
            > "$G/$name.server.log" 2>&1 < /dev/null &
        local srv=$!
        local up=0
        for _ in $(seq 1 180); do
            if curl -s -m 5 "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1; then up=1; break; fi
            kill -0 $srv 2>/dev/null || break
            sleep 5
        done
        if [ $up = 1 ]; then
            say "$name: server up; gate starting"
            local t0=$(date +%s)
            python3 bench/quality/run.py --model "$name" --port $PORT --repeat 3 --out "$G/$name.json" \
                > "$G/$name.gate.txt" 2>&1
            say "$name: gate exit $? after $(( $(date +%s) - t0 )) s: $(tail -1 "$G/$name.gate.txt")"
        else
            say "$name: the server did not come up; $(tail -3 "$G/$name.server.log" | tr '\n' ' ' | cut -c1-400)"
        fi
        # stop the server's whole session (it and its engine), and wait until the card is free again
        kill -TERM -- -$srv 2>/dev/null; sleep 10; kill -KILL -- -$srv 2>/dev/null
        wait $srv 2>/dev/null
        for _ in $(seq 1 30); do
            [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 100 ] && break; sleep 2
        done
        say "$name: server stopped; card at $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) MiB"
    )
    python3 - "$G/$name.json" "$name" "$model" "$*" <<'EOF'
import json, os, subprocess, sys
path, name, model, extra = sys.argv[1:]
if not os.path.exists(path):
    sys.exit(0)
d = json.load(open(path))
gov = open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
for row in d["rows"]:
    for i, a in enumerate(row["attempts"], 1):
        u = a.get("usage") or {}
        rec = {"suite": "m4-gate-fix", "tool": "strata-fourgbvram", "test": row["id"], "run": i,
               "exit": 0 if a["pass"] else 1, "model": os.path.basename(model), "args": extra, "governor": gov,
               "wall_ms": int(a["seconds"] * 1000), "n_prompt": u.get("prompt_tokens"),
               "n_gen": u.get("completion_tokens"), "variant": name, "pass": a["pass"],
               "reasoning_chars": a["reasoning_chars"], "answer": a["answer"][:400]}
        subprocess.run(["python3", os.path.expanduser("~/2gbvram/bench/record.py")], input=json.dumps(rec), text=True,
                       check=True)
print(f"{name}: {d['passed']}/{d['total']} every attempt, {d['passed_any']}/{d['total']} at least once")
EOF
}

M2=$W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf; M3=$W/models/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf; M4=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
gate q4km-q5k "$M4" --dense-type q5_k
gate q3km-q5k "$M3" --dense-type q5_k
gate q2kxl "$M2"
say "all done"
touch "$G/DONE"
