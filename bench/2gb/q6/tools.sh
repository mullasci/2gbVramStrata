#!/bin/bash
# tools.sh ENGINE NAME MODEL ENGINE-ARGS... - the gate's tool_loop prompt (a plan of three tool calls) alone, through the server as gate_build.sh asks it, at
# nine shares of the prompt's experts on the processor.  The gate's three attempts are one answer three times; each share rounds the prompt's reading in
# its own way, so nine of them tell a near-tie from a weakness.  One attempt a server: its next ones would take the prompt from its cache.
# TREE in the environment: the repository whose server and gate to run.  Results q6/tools/<name>-<share>.json; suite q6-tools in bench.db.
set -u
W=~/2gbvram; G=$W/q6/tools; E=$1 name=$2 model=$3; shift 3; R=${TREE:?the source tree}; PORT=8096; mkdir -p $G; export PYTHONPATH=$W/pylib; good=0 all=0
for s in ${SHARES:-0 0.25 0.5 0.6 0.65 0.7 0.75 0.9 1}; do id=$name-$s; rm -f $G/$id.json
    python3 - "$G/$id.cfg.json" "$E" "$model" "$name" "$G/$id.engine.log" $PORT "$@" --cpu-share $s <<'PY'
import json, os, sys
cfg, exe, model, name, log, port, *extra = sys.argv[1:]
json.dump({"exe": exe, "args": ["--model", model, "--max-context", "24576", "--threads", "10"] + extra, "cwd": os.path.expanduser("~/2gbvram/2gbVramStrata"),
           "tokenizer": os.path.expanduser("~/2gbvram/tok/qwen4/tokenizer"), "model_name": name, "display_name": name, "log": log, "port": int(port)}, open(cfg, "w"), indent=1)
PY
    ( exec 9>"$W/bench.lock"; flock 9; cd "$R" || exit 1
      setsid python3 -m serve.server --engine strata --config "$G/$id.cfg.json" --port $PORT > "$G/$id.server.log" 2>&1 < /dev/null & srv=$!
      for _ in $(seq 1 180); do curl -s -m 5 "http://127.0.0.1:$PORT/v1/models" > /dev/null 2>&1 && break; kill -0 $srv 2>/dev/null || break; sleep 1; done
      python3 bench/quality/run.py --model "$name" --port $PORT --repeat 1 --only tool_loop --out "$G/$id.json" > "$G/$id.txt" 2>&1
      kill -TERM -- -$srv 2>/dev/null; sleep 4; kill -KILL -- -$srv 2>/dev/null; wait $srv 2>/dev/null
      for _ in $(seq 1 30); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 100 ] && break; sleep 1; done )
    all=$((all + 1)); r=$(python3 - "$G/$id.json" "$name" "$model" "$s" "$*" <<'PY'
import json, os, re, subprocess, sys
path, name, model, share, extra = sys.argv[1:]
if not os.path.exists(path): print("no answer"); sys.exit(0)
a = json.load(open(path))["rows"][0]["attempts"][0]; u = a.get("usage") or {}
subprocess.run(["python3", os.path.expanduser("~/2gbvram/bench/record.py")], check=True, text=True, stdout=subprocess.DEVNULL, input=json.dumps({"suite": "q6-tools", "tool": "strata-fourgbvram", "test": f"tool_loop/{name}/share{share}",
    "run": 1, "exit": 0 if a["pass"] else 1, "model": os.path.basename(model), "args": f"{extra} --cpu-share {share}", "wall_ms": int(a["seconds"] * 1000), "n_prompt": u.get("prompt_tokens"), "n_gen": u.get("completion_tokens"),
    "variant": name, "pass": a["pass"], "reasoning_chars": a["reasoning_chars"], "answer": a["answer"][:400]}))
print("pass" if a["pass"] else "fail", "+".join(re.findall(r'"name": *"(\w+)"', a["answer"])) or a["answer"][:60].replace("\n", " "))
PY
); case $r in pass*) good=$((good + 1)) ;; esac; echo "$(date "+%F %T") $name, share $s: $r"; sleep 2; done
echo "$name: tool_loop passed at $good of $all shares"
