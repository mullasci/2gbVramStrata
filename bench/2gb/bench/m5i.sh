#!/bin/bash
# m5i.sh - the indexer stage by stage at the long prompt's last token: the engine's query, block keys (pooled, then
# normed and turned) and scores against llama.cpp's indexer_q, indexer_k_pooled, indexer_k and indexer_score.
set -u
W=~/2gbvram; N=$W/m5; L=$N/long
while [ ! -f "$N/DONE_Z" ]; do sleep 10; done
cd "$W/2gbVramStrata" || exit 1
cmake --build build-sm61-mmq -j16 --target strata-fourgbvram > "$N/build-i.log" 2>&1 || { echo "build failed" > "$N/stages.txt"; exit 1; }
cp build-sm61-mmq/strata-fourgbvram "$W/bin/strata-fourgbvram.m5-i"
VL=$N/stages-ll; VE=$N/stages-eng
rm -rf "$VL" "$VE"; mkdir -p "$VL" "$VE"
LLCB_DIR=$VL CUDA_VISIBLE_DEVICES="" nice -n 5 "$N/llcb" "$W/models/Qwen4-35B-A3B-UD-IQ2_XS-llama.gguf" "$L/plong.ids" \
    indexer_q indexer_k indexer_score > "$N/stages-ll.txt" 2> "$N/stages-ll.err"
(
    exec 9>"$W/bench.lock"; flock 9
    STRATA_DUMP_DIR=$VE "$W/bin/strata-fourgbvram.m5-i" --model "$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf" \
        --tokens "$(cat "$L/plong.ids")" --max-new 1 --no-draft --max-context 4096 > "$N/stages-eng.out" 2> "$N/stages-eng.err"
)
python3 - "$VL" "$VE" <<'PY' > "$N/stages.txt" 2>&1
import array, math, os, sys
VL, VE = sys.argv[1:]
def load(p):
    a = array.array("f")
    with open(p, "rb") as f:
        a.frombytes(f.read())
    return list(a)
def cmp(a, b):
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    d = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))); nb = math.sqrt(sum(y * y for y in b)) or 1e-30
    na = math.sqrt(sum(x * x for x in a)) or 1e-30
    cos = sum(x * y for x, y in zip(a, b)) / (na * nb)
    return f"n {n} rel L2 {d / nb:.4f} cos {cos:.5f}  |e| {na:.3f} |l| {nb:.3f}  e[:3] {[round(x, 4) for x in a[:3]]} l[:3] {[round(x, 4) for x in b[:3]]}"
for il in (3, 7, 39):
    for e, l in (("iq", f"indexer_q-{il}"), ("ipool", f"indexer_k_pooled-{il}"), ("ikb", f"indexer_k-{il}"),
                 ("iscore", f"indexer_score-{il}")):
        pe, pl = f"{VE}/pos2537-blk{il}-{e}.f32", f"{VL}/{l}.f32"
        if os.path.exists(pe) and os.path.exists(pl):
            print(f"layer {il:2d} {e:6s} ~ {l:22s} {cmp(load(pe), load(pl))}")
        else:
            print(f"layer {il:2d} {e:6s}: missing {pe if not os.path.exists(pe) else pl}")
PY
touch "$N/DONE_I"
