#!/bin/bash
# reading prompts with the staged experts in one launch ("one"), as the engine has it ("default") or a launch a size class (STRATA_FOURGBVRAM_STAGED_TILES).
#   tiles.sh ENGINE SUITE "MODELS" "PROMPTS" "RUNS" LIST ...    MODELS of q36 q4, PROMPTS of plong c3 a32000, LIST: one, default, or 8,16,32 or the like; with @0.55 another share for the CPU
W=~/2gbvram; export ENGINE=$1; S=$2 MM=$3 PP=$4 RR=$5; shift 5; exec 9<> $W/bench.lock; cd "$(dirname "$0")" || exit 1
for m in $MM; do export MODEL=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf; a="--dense-type q5_k"
  [ $m = q4 ] && export MODEL=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf && a=""
  flock 9; $ENGINE --model $MODEL $a --tokens @$W/prompts/plong.ids --max-new 4 > /dev/null 2>&1; flock -u 9     # the file in the page cache
  for r in $RR; do for p in $PP; do f=$W/m7/$p.ids; [ -e $f ] || f=$W/prompts/$p.ids; flock 9
    for t in "$@"; do v=${t%@*}; c=""; [ "$v" != "$t" ] && c="--cpu-share ${t#*@}"; [ $v = one ] && v=0; [ $v = default ] && v=""; STRATA_FOURGBVRAM_STAGED_TILES=$v ./ebench-locked.sh $S $m/$p/$t $r $f --max-new 16 --max-context 40960 $a $c > /dev/null
      python3 - $S $m/$p/$t $r <<'P'
import json, os, sqlite3, sys
c = sqlite3.connect(os.path.expanduser("~/2gbvram/results/bench.db"))
x = c.execute("select exit, peak_mib, tps, extra from runs where suite=? and test=? and run=? order by id desc limit 1", sys.argv[1:]).fetchone()
e = json.loads(x[3] or "{}")
print(*sys.argv[2:], "exit", x[0], "peak", x[1], "decode", x[2], {k: v for k, v in e.items() if "prompt" in k or k in ("ids_md5", "answer_md5", "disk_mib")}, flush=True)
P
    done; flock -u 9; done; done; done
