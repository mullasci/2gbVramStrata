#!/bin/bash
# m5d.sh TAG [ENGINE-ARGS...] - M5, layer by layer: the 4th token of p1's prompt (the n-gram window full) through
# llama.cpp (llcb, CPU) and through the engine (--dump-layers, a token a call), each stage's row compared by its sum,
# sum of |x| and first values.  Waits for m5/BUILT.  Writes m5/layers-TAG.txt; then m5/DONE_D-TAG.
set -u
TAG=$1; shift
W=~/2gbvram; N=$W/m5; LL=$W/llama.cpp
rm -f "$N/DONE_D-$TAG"
while [ ! -f "$N/BUILT" ]; do sleep 5; done
grep -q "engine 0 dump 0" "$N/BUILT" || { echo "build failed" > "$N/layers-$TAG.txt"; touch "$N/DONE_D-$TAG"; exit 1; }
cd "$W/2gbVramStrata" || exit 1
E=$W/bin/strata-fourgbvram.m5-$TAG
cp build-sm61-mmq/strata-fourgbvram "$E"
IDS=248045,846,198,814
echo "$IDS" > "$N/ids4"
[ -x "$N/llcb" ] && [ "$N/llcb" -nt "$W/bench/llcb.cpp" ] || g++ -O2 -std=c++17 "$W/bench/llcb.cpp" -I "$LL/include" \
    -I "$LL/ggml/include" -L "$LL/build-sm61/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$LL/build-sm61/bin" -o "$N/llcb"
CUDA_VISIBLE_DEVICES="" "$N/llcb" "$W/models/Qwen4-35B-A3B-UD-IQ2_XS-llama.gguf" "$N/ids4" hc_mixed l_last attn_output \
    linear_attn_out ffn_out ple_embd ple_gate result_norm > "$N/llcb-$TAG.txt" 2> "$N/llcb-$TAG.err"
(
    exec 9>"$W/bench.lock"; flock 9
    "$E" --model "$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf" --tokens "$IDS" --max-new 1 --no-draft \
        --dump-layers --prompt-batch 1 --max-context 512 "$@" > "$N/eng-$TAG.out" 2> "$N/eng-$TAG.err"
)
python3 - "$N/llcb-$TAG.txt" "$N/eng-$TAG.err" <<'PY' > "$N/layers-$TAG.txt" 2>&1
import re, sys
ll = {}
order = []
for line in open(sys.argv[1]):
    m = re.match(r"(\S+)\s+ne=\S+ n=(\d+) sum=(\S+) abs=(\S+) first=(\S+) (\S+) (\S+)", line)
    if not m:
        continue
    name = m.group(1)
    k = name
    i = 1
    while k in ll:   # a name met twice in a layer (the two hc_mixed): #2
        i += 1
        k = f"{name}#{i}"
    ll[k] = tuple(float(x) for x in m.groups()[2:])
    order.append(k)
eng = {}
for line in open(sys.argv[2]):
    m = re.match(r"dump pos=(\d+) blk=(-?\d+) (\S+)\s+n=(\d+) sum=(\S+) abs=(\S+) first=(\S+) (\S+) (\S+)", line)
    if not m or m.group(1) != "3":
        continue
    eng[(int(m.group(2)), m.group(3))] = tuple(float(x) for x in m.groups()[4:])
def pair(il, e, l):
    a, b = eng.get((il, e)), ll.get(l)
    if a is None or b is None:
        return None
    rel = abs(a[1] - b[1]) / max(abs(b[1]), 1e-9)
    return f"blk {il:2d} {e:8s} ~ {l:22s} abs {a[1]:14.4f} vs {b[1]:14.4f} (rel {rel:.2e})  sum {a[0]:12.4f} vs {b[0]:12.4f}  first {a[2]:.5f} vs {b[2]:.5f}"
rows = []
if (1, "ple_emb") in eng:
    rows.append(pair(1, "ple_emb", "ple_embd"))
    rows.append(pair(1, "ple_gate", "ple_gate-1"))
for il in range(40):
    attn = f"attn_output-{il}" if f"attn_output-{il}" in ll else f"linear_attn_out-{il}"
    for e, l in (("attn_in", f"hc_mixed-{il}"), ("attn", attn), ("ffn_in", f"hc_mixed-{il}#2"), ("ffn", f"ffn_out-{il}"),
                 ("res", f"l_last-{il}")):
        rows.append(pair(il, e, l))
print("\n".join(r for r in rows if r))
print(f"llama.cpp tensors: {len(ll)}, engine rows at pos 3: {len(eng)}")
PY
touch "$N/DONE_D-$TAG"
