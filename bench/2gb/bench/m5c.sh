#!/bin/bash
# m5c.sh - a baseline for M5's KL: the engine against llama.cpp on Qwen3.6 UD-Q2_K_XL as the file has it (no
# --dense-type), on p1-p3, as m5b.sh measures Qwen4: llama.cpp's 128 greedy tokens (CPU), then the engine's logits of
# those steps (logits_dump, --no-gpu-experts).  How close the engine's own arithmetic gets on a model it has run since
# M0, so that Qwen4's distance can be read against it.  Log m5/log.txt; then m5/DONE_C.
set -u
W=~/2gbvram; N=$W/m5; LOG=$N/log.txt; NV=248320
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
rm -f "$N/DONE_C"
M=$W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf
D=$W/2gbVramStrata/build-sm61/fourgbvram_logits_dump
mkdir -p "$N/q36"
for p in p1 p2 p3; do
    CUDA_VISIBLE_DEVICES="" nice -n 5 "$N/llgen" "$M" --gen "$W/prompts/$p.ids" 128 "$N/q36/ref-$p.f32" > "$N/q36/ref-$p.ids" 2> "$N/q36/ref-$p.err"
    say "[q36] $p: llama.cpp 128 tokens, exit $?"
done
(
    exec 9>"$W/bench.lock"; flock 9
    for p in p1 p2 p3; do
        dec=$(tr ',' '\n' < "$N/q36/ref-$p.ids" | head -127 | paste -sd,)
        "$D" "$M" --tokens "@$W/prompts/$p.ids" --decode "$dec" --out "$N/q36" --max-context 4096 --no-gpu-experts \
            > "$N/q36/dump-$p.out" 2> "$N/q36/dump-$p.err"
        rc=$?
        cat "$N/q36/prompt_logits.f32" "$N/q36/decode_logits.f32" > "$N/q36/eng.f32" 2>/dev/null
        rm -f "$N/q36/prompt_logits.f32" "$N/q36/decode_logits.f32"
        last=$(tr ',' '\n' < "$W/prompts/$p.ids" | tail -1)
        echo "$last,$(cat "$N/q36/ref-$p.ids")" > "$N/q36/kl-$p.ids"
        say "[q36] $p: engine logits exit $rc vs llama.cpp's: $($W/m4/klcmp "$N/q36/ref-$p.f32" "$N/q36/eng.f32" "$N/q36/kl-$p.ids" $NV)"
        rm -f "$N/q36/eng.f32"
    done
)
touch "$N/DONE_C"
