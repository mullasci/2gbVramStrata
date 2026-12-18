#!/bin/bash
# m5e.sh TAG [ENGINE-ARGS...] - m5d.sh's comparison element by element: the 4th token's rows written whole by llama.cpp
# (llcb, LLCB_DIR) and by the engine (--dump-layers, STRATA_DUMP_DIR), each stage's relative L2 error and cosine.
# Waits for m5/BUILT.  Writes m5/vec-TAG.txt; then m5/DONE_E-TAG.
set -u
TAG=$1; shift
W=~/2gbvram; N=$W/m5; LL=$W/llama.cpp
rm -f "$N/DONE_E-$TAG"
while [ ! -f "$N/BUILT" ]; do sleep 5; done
grep -q "engine 0 dump 0" "$N/BUILT" || { echo "build failed" > "$N/vec-$TAG.txt"; touch "$N/DONE_E-$TAG"; exit 1; }
cd "$W/2gbVramStrata" || exit 1
E=$W/bin/strata-fourgbvram.m5-$TAG
cp build-sm61-mmq/strata-fourgbvram "$E"
g++ -O2 -std=c++17 "$W/bench/llcb.cpp" -I "$LL/include" -I "$LL/ggml/include" -L "$LL/build-sm61/bin" -lllama -lggml \
    -lggml-base -Wl,-rpath,"$LL/build-sm61/bin" -o "$N/llcb" 2> "$N/llcb-build.err" || { cat "$N/llcb-build.err" > "$N/vec-$TAG.txt"; exit 1; }
VL=$N/vec-ll-$TAG; VE=$N/vec-eng-$TAG
rm -rf "$VL" "$VE"; mkdir -p "$VL" "$VE"
LLCB_DIR=$VL CUDA_VISIBLE_DEVICES="" "$N/llcb" "$W/models/Qwen4-35B-A3B-UD-IQ2_XS-llama.gguf" "$N/ids4" hc_mixed l_last \
    linear_attn_out attn_output ffn_out ple_embd ple_gate result_norm hc_gate hc_norm model.input_embed hc_lo > "$N/llcb-$TAG.txt" 2> "$N/llcb-$TAG.err"
(
    exec 9>"$W/bench.lock"; flock 9
    STRATA_DUMP_DIR=$VE "$E" --model "$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf" --tokens "$(cat "$N/ids4")" \
        --max-new 1 --no-draft --dump-layers --prompt-batch 1 --max-context 512 "$@" > "$N/eng-$TAG.out" 2> "$N/eng-$TAG.err"
)
python3 - "$VL" "$VE" <<'PY' > "$N/vec-$TAG.txt" 2>&1
import array, math, os, sys
VL, VE = sys.argv[1:]
def load(p):
    a = array.array("f")
    with open(p, "rb") as f:
        a.frombytes(f.read())
    return a
def cmp(e, l):
    if not (os.path.exists(e) and os.path.exists(l)):
        return None
    a, b = load(e), load(l)
    if len(a) != len(b):
        return f"lengths {len(a)} vs {len(b)}"
    d = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    nb = math.sqrt(sum(y * y for y in b)); na = math.sqrt(sum(x * x for x in a))
    cos = sum(x * y for x, y in zip(a, b)) / max(na * nb, 1e-30)
    return f"rel L2 {d / max(nb, 1e-30):.4f}  cos {cos:.6f}  |e| {na:.3f} |l| {nb:.3f}"
rows = [("embed", 0, "model.input_embed"), ("ple_emb", 1, "ple_embd"), ("ple_gate", 1, "ple_gate-1")]
for il in range(3):
    rows += [("hc_norm", il, f"hc_norm-{il}"), ("hc_gate", il, f"hc_gate-{il}")]
for il in range(40):
    att = "linear_attn_out-%d" % il if os.path.exists(f"{VL}/linear_attn_out-{il}.f32") else "attn_output-%d" % il
    rows += [("attn_in", il, f"hc_mixed-{il}"), ("attn", il, att), ("ffn_in", il, f"hc_mixed-{il}#2"),
             ("ffn", il, f"ffn_out-{il}"), ("res", il, f"l_last-{il}")]
rows.append(("out_norm", 40, "result_norm"))
for e, il, l in rows:
    r = cmp(f"{VE}/pos3-blk{il}-{e}.f32", f"{VL}/{l}.f32")
    if r:
        print(f"blk {il:2d} {e:8s} ~ {l:22s} {r}")
PY
touch "$N/DONE_E-$TAG"
