#!/bin/bash
# m5b.sh TAG [ENGINE-ARGS...] - M5's check: Qwen4-35B-A3B UD-IQ2_XS on the engine of the working tree against llama.cpp's
# greedy reference (m5a2.sh).  Waits for m5/BUILT and m5/DONE_A, then takes the card (bench.lock).
#   1. bin/strata-fourgbvram.m5-TAG; p1-p3: 128 greedy tokens, --no-draft, compared with llama.cpp's
#   2. the logits of each of llama.cpp's 128 steps (logits_dump: the prompt, then its tokens fed one at a time): KL and
#      top-1 against llama.cpp's
# Log m5/log.txt; then m5/DONE_B-TAG.
set -u
TAG=$1; shift
W=~/2gbvram; N=$W/m5; LOG=$N/log.txt
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
rm -f "$N/DONE_B-$TAG"
while [ ! -f "$N/BUILT" ] || [ ! -f "$N/DONE_A" ]; do sleep 10; done
say "[$TAG] build: $(cat "$N/BUILT")"
grep -q "engine 0 dump 0" "$N/BUILT" || { say "[$TAG] the build failed: nothing run"; touch "$N/DONE_B-$TAG"; exit 1; }
cd "$W/2gbVramStrata" || exit 1
E=$W/bin/strata-fourgbvram.m5-$TAG
cp build-sm61-mmq/strata-fourgbvram "$E"
cp build-sm61/fourgbvram_logits_dump "$N/logits_dump-$TAG"
M=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
NV=248320
(
    exec 9>"$W/bench.lock"; flock 9
    say "[$TAG] card free ($(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) MiB used); args: $*"
    for p in p1 p2 p3; do
        mkdir -p "$N/$TAG-$p"
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 > "$N/$TAG-$p/vram" &
        mon=$!
        "$E" --model "$M" --tokens "$(cat "$N/$p.ids")" --max-new 128 --no-draft --max-context 4096 "$@" \
            > "$N/$TAG-$p/out" 2> "$N/$TAG-$p/err"
        rc=$?
        kill $mon; wait $mon 2>/dev/null
        python3 - "$N/ref-$p.ids" "$N/$TAG-$p/out" <<'PY' > "$N/$TAG-$p/cmp"
import sys
ref = [int(x) for x in open(sys.argv[1]).read().strip().split(",") if x]
out = open(sys.argv[2]).read().strip()
got = [int(x) for x in out.split(",") if x.strip().lstrip("-").isdigit()]
same = 0
for a, b in zip(ref, got):
    if a != b:
        break
    same += 1
print(f"{same}/{len(ref)} tokens as llama.cpp's (engine wrote {len(got)})" +
      ("" if same == len(ref) or same == len(got) else f"; first difference at {same}: llama.cpp {ref[same]}, engine {got[same]}"))
PY
        say "[$TAG] $p: exit $rc, peak $(sort -n "$N/$TAG-$p/vram" | tail -1) MiB: $(cat "$N/$TAG-$p/cmp")"
        say "[$TAG]     $(grep -E "^prompt " "$N/$TAG-$p/err" | cut -c1-160)"
        [ $rc -ne 0 ] && say "[$TAG]     $(tail -2 "$N/$TAG-$p/err" | tr '\n' ' ' | cut -c1-300)"
        # the logits of llama.cpp's own steps
        last=$(tr ',' '\n' < "$N/$p.ids" | tail -1)
        dec=$(tr ',' '\n' < "$N/ref-$p.ids" | head -127 | paste -sd,)
        "$N/logits_dump-$TAG" "$M" --tokens "@$N/$p.ids" --decode "$dec" --out "$N/$TAG-$p" --max-context 4096 \
            --no-gpu-experts "$@" > "$N/$TAG-$p/dump.out" 2> "$N/$TAG-$p/dump.err"
        rc=$?
        cat "$N/$TAG-$p/prompt_logits.f32" "$N/$TAG-$p/decode_logits.f32" > "$N/$TAG-$p/eng.f32" 2>/dev/null
        rm -f "$N/$TAG-$p/prompt_logits.f32" "$N/$TAG-$p/decode_logits.f32"
        echo "$last,$(cat "$N/ref-$p.ids")" > "$N/$TAG-$p/kl.ids"
        if [ $rc -eq 0 ]; then
            say "[$TAG] $p: logits vs llama.cpp's: $($W/m4/klcmp "$N/ref-$p.f32" "$N/$TAG-$p/eng.f32" "$N/$TAG-$p/kl.ids" $NV)"
        else
            say "[$TAG] $p: logits dump exit $rc: $(tail -2 "$N/$TAG-$p/dump.err" | tr '\n' ' ' | cut -c1-300)"
        fi
        rm -f "$N/$TAG-$p/eng.f32"
    done
)
touch "$N/DONE_B-$TAG"
