#!/bin/bash
# The server of SRC (a tree of this repository) with the engine EXE for the model q36 or q4, on 127.0.0.1:8096 of the card's
# machine, until the file RUN in the folder OUT is removed.  Holds the card's lock (~/2gbvram/bench.lock) all the time.
#   serve.sh q36|q4 SRC EXE OUT [KEY=JSON ...]      (KEY=JSON: more keys for the server's config)
M=$1 SRC=$(realpath "$2") EXE=$(realpath "$3"); mkdir -p "$4"; OUT=$(realpath "$4"); shift 4
W=~/2gbvram; export PYTHONPATH=$W/pylib PYTHONDONTWRITEBYTECODE=1
python3 - "$M" "$SRC" "$EXE" "$OUT" "$W" "$@" > "$OUT/cfg.json" <<'P'
import json, sys
m, src, exe, out, w = sys.argv[1:6]
f, tok, more = {"q36": ("Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "qwen36", ["--dense-type", "q5_k"]),
                "q4": ("Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf", "qwen4", [])}[m]
cfg = {"exe": exe, "args": ["--model", f"{w}/models/{f}", "--threads", "10", "--max-context", "131072",
       "--conversation-cache-mib", "4096", "--conversation-cache-slots", "4"] + more, "cwd": src,
       "tokenizer": f"{w}/tok/{tok}/tokenizer", "model_name": m, "display_name": m, "log": f"{out}/engine.log", "port": 8096}
cfg.update((k, json.loads(v)) for k, v in (a.split("=", 1) for a in sys.argv[6:]))
print(json.dumps(cfg, indent=1))
P
exec 9> $W/bench.lock; flock 9; touch "$OUT/RUN"; cd "$SRC" || exit 1
setsid python3 -m serve.server --engine strata --config "$OUT/cfg.json" --port 8096 --host 127.0.0.1 > "$OUT/server.log" 2>&1 < /dev/null 9>&- &
P=$!
while [ -e "$OUT/RUN" ] && kill -0 $P 2>/dev/null; do sleep 1; done
kill -- -$P 2>/dev/null; for k in $(seq 20); do kill -0 -- -$P 2>/dev/null || break; sleep 1; done; kill -9 -- -$P 2>/dev/null
echo "$(date '+%F %T') server ended" >> "$OUT/server.log"
