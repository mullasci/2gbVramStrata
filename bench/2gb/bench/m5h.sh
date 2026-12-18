#!/bin/bash
# m5h.sh - the indexer's picks against llama.cpp's: the long prompt's last token (position 2537), each attention
# layer's cells, the engine's (STRATA_DUMP_DIR, qsa_attend()) against llama.cpp's indexer_top_k (llcb).  Waits for
# m5/DONE_GRID (no build while the grid times its runs).  Writes m5/picks.txt; then m5/DONE_H.
set -u
W=~/2gbvram; N=$W/m5; LL=$W/llama.cpp; L=$N/long
rm -f "$N/DONE_H"
while [ ! -f "$N/DONE_GRID" ]; do sleep 10; done
cd "$W/2gbVramStrata" || exit 1
cmake --build build-sm61-mmq -j16 --target strata-fourgbvram > "$N/build-h.log" 2>&1 || { echo "build failed" > "$N/picks.txt"; touch "$N/DONE_H"; exit 1; }
cp build-sm61-mmq/strata-fourgbvram "$W/bin/strata-fourgbvram.m5-h"
g++ -O2 -std=c++17 "$W/bench/llcb.cpp" -I "$LL/include" -I "$LL/ggml/include" -L "$LL/build-sm61/bin" -lllama -lggml \
    -lggml-base -Wl,-rpath,"$LL/build-sm61/bin" -o "$N/llcb" 2> "$N/llcb-build.err"
VL=$N/picks-ll; VE=$N/picks-eng
rm -rf "$VL" "$VE"; mkdir -p "$VL" "$VE"
LLCB_DIR=$VL CUDA_VISIBLE_DEVICES="" nice -n 5 "$N/llcb" "$W/models/Qwen4-35B-A3B-UD-IQ2_XS-llama.gguf" "$L/plong.ids" \
    indexer_top_k > "$N/picks-ll.txt" 2> "$N/picks-ll.err"
(
    exec 9>"$W/bench.lock"; flock 9
    STRATA_DUMP_DIR=$VE "$W/bin/strata-fourgbvram.m5-h" --model "$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf" \
        --tokens "$(cat "$L/plong.ids")" --max-new 1 --no-draft --max-context 4096 --head-rows 65536 --no-gpu-experts \
        --prompt-batch 64 > "$N/picks-eng.out" 2> "$N/picks-eng.err"
)
python3 - "$VL" "$VE" <<'PY' > "$N/picks.txt" 2>&1
import array, glob, os, re, sys
VL, VE = sys.argv[1:]
def ints(p):
    a = array.array("i")
    with open(p, "rb") as f:
        a.frombytes(f.read())
    return list(a)
for e in sorted(glob.glob(f"{VE}/pos2537-blk*-cells.i32"), key=lambda p: int(re.search(r"blk(\d+)", p).group(1))):
    il = int(re.search(r"blk(\d+)", e).group(1))
    lpath = f"{VL}/indexer_top_k-{il}.i32"
    if not os.path.exists(lpath):
        print(f"layer {il}: no llama.cpp picks"); continue
    ec, lc = set(ints(e)), set(ints(lpath))
    eb = {c // 4 for c in ec if c < 2536}
    lb_full = {b for b in {c // 4 for c in lc} if all(4 * b + j in lc for j in range(4)) and 4 * b + 3 < 2536}
    print(f"layer {il:2d}: cells engine {len(ec)} llama.cpp {len(lc)} both {len(ec & lc)}; whole blocks engine {len(eb)} "
          f"llama.cpp {len(lb_full)} both {len(eb & lb_full)}; tail engine {sorted(c for c in ec if c >= 2536)}")
PY
touch "$N/DONE_H"
