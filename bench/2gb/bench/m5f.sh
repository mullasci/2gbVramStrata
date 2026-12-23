#!/bin/bash
# m5f.sh TAG [ENGINE-ARGS...] - Qwen4's sparse attention against llama.cpp past the indexer's 2,051 positions: the
# long prompt (prompts/plong, re-tokenized for Qwen4, thinking off), llama.cpp's 64 greedy tokens and their logits (CPU),
# then the engine's logits of those steps with the indexer (default) and without it (STRATA_QSA=0).  KL and top-1 of
# each against llama.cpp.  Log m5/log.txt; then m5/DONE_F-TAG.
set -u
TAG=$1; shift
W=~/2gbvram; N=$W/m5; LOG=$N/log.txt; NV=248320
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
rm -f "$N/DONE_F-$TAG"
L=$N/long; mkdir -p "$L"
if [ ! -s "$L/ref.ids" ]; then
    cd "$W/2gbVramStrata" || exit 1
    PYTHONPATH=$W/pylib:$W/2gbVramStrata/tools python3 - "$W/prompts/plong.ids" "$L/plong.ids" <<'PY'
import os
import sys, strata_tokenizer as ST
q36 = ST.Tokenizer.from_dir(os.path.expanduser("~/2gbvram/tok/qwen36/tokenizer"))
q4 = ST.Tokenizer.from_gguf(os.path.expanduser("~/2gbvram/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"))
text = q36.decode([int(x) for x in open(sys.argv[1]).read().split(",")])
# Qwen4's assistant turn with thinking off: "<think></think>" where Qwen3.6's has "<think>\n\n</think>\n\n"
head, sep, _ = text.rpartition("<|im_start|>assistant\n")
text = head + sep + "<think></think>"
ids = q4.encode(text, parse_special=True)
open(sys.argv[2], "w").write(",".join(map(str, ids)))
print(len(ids), "tokens")
PY
    say "[long] the prompt: $(tr ',' '\n' < "$L/plong.ids" | wc -l) tokens for Qwen4"
    t0=$(date +%s)
    CUDA_VISIBLE_DEVICES="" nice -n 5 "$N/llgen" "$W/models/Qwen4-35B-A3B-UD-IQ2_XS-llama.gguf" --gen "$L/plong.ids" 64 \
        "$L/ref.f32" > "$L/ref.ids" 2> "$L/ref.err"
    say "[long] llama.cpp 64 tokens, exit $? after $(( $(date +%s) - t0 )) s"
fi
while [ ! -f "$N/BUILT" ]; do sleep 5; done
grep -q "engine 0 dump 0" "$N/BUILT" || { say "[long-$TAG] the build failed"; touch "$N/DONE_F-$TAG"; exit 1; }
cp "$W/2gbVramStrata/build-sm61/fourgbvram_logits_dump" "$N/logits_dump-$TAG"
M=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
last=$(tr ',' '\n' < "$L/plong.ids" | tail -1)
echo "$last,$(cat "$L/ref.ids")" > "$L/kl.ids"
dec=$(tr ',' '\n' < "$L/ref.ids" | head -63 | paste -sd,)
(
    exec 9>"$W/bench.lock"; flock 9
    for mode in qsa dense; do
        d=$L/$TAG-$mode; mkdir -p "$d"
        if [ $mode = dense ]; then export STRATA_QSA=0; else unset STRATA_QSA; fi
        t0=$(date +%s)
        "$N/logits_dump-$TAG" "$M" --tokens "@$L/plong.ids" --decode "$dec" --out "$d" --max-context 4096 "$@" \
            > "$d/out" 2> "$d/err"
        rc=$?
        cat "$d/prompt_logits.f32" "$d/decode_logits.f32" > "$d/eng.f32" 2>/dev/null
        rm -f "$d/prompt_logits.f32" "$d/decode_logits.f32"
        say "[long-$TAG] engine $mode, exit $rc after $(( $(date +%s) - t0 )) s, vs llama.cpp: $($W/m4/klcmp "$L/ref.f32" "$d/eng.f32" "$L/kl.ids" $NV)"
        [ $rc -ne 0 ] && say "[long-$TAG]     $(tail -2 "$d/err" | tr '\n' ' ' | cut -c1-300)"
    done
    unset STRATA_QSA
    say "[long-$TAG] engine qsa vs engine dense: $($W/m4/klcmp "$L/$TAG-dense/eng.f32" "$L/$TAG-qsa/eng.f32" "$L/kl.ids" $NV)"
    rm -f "$L/$TAG-qsa/eng.f32" "$L/$TAG-dense/eng.f32"
)
touch "$N/DONE_F-$TAG"
