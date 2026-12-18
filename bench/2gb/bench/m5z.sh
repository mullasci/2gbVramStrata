#!/bin/bash
# m5z.sh - M5's closing checks, after m5h.sh: the unit tests the working tree touches, Qwen3.6 UD-Q2_K_XL's answers
# with the new engine against section 13's (bin/strata-fourgbvram.c2f; every change is Qwen4's or off for Qwen3.6, so
# they should be the same tokens), and Qwen4 with no flags (the 2 GB card's own settings) on p1-p3 against llama.cpp.
# Log m5/log.txt; then m5/DONE_Z.
set -u
W=~/2gbvram; N=$W/m5; LOG=$N/log.txt
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
rm -f "$N/DONE_Z"
while [ ! -f "$N/DONE_H" ] || [ ! -f "$N/BUILT" ]; do sleep 10; done
grep -q "engine 0 dump 0" "$N/BUILT" || { say "[z] the build failed"; touch "$N/DONE_Z"; exit 1; }
cd "$W/2gbVramStrata" || exit 1
E=$W/bin/strata-fourgbvram.m5-z
cp build-sm61-mmq/strata-fourgbvram "$E"
cmake --build build-sm61 -j16 --target fourgbvram_pascal_launches_test pascal_mmvq_parity > "$N/build-tests.log" 2>&1
say "[z] tests build exit $?"
(
    exec 9>"$W/bench.lock"; flock 9
    ./build-sm61/fourgbvram_pascal_launches_test > "$N/t-launches.txt" 2>&1; say "[z] fourgbvram_pascal_launches_test exit $?: $(tail -1 "$N/t-launches.txt")"
    ./build-sm61/pascal_mmvq_parity > "$N/t-parity.txt" 2>&1; say "[z] pascal_mmvq_parity exit $?: $(tail -1 "$N/t-parity.txt")"
    Q36=$W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf
    for p in p1 p2 p3; do
        for b in c2f m5-z; do
            "$W/bin/strata-fourgbvram.$b" --model "$Q36" --tokens "$(cat "$W/prompts/$p.ids")" --max-new 128 \
                > "$N/z-q36-$b-$p.out" 2> "$N/z-q36-$b-$p.err"
        done
        if cmp -s "$N/z-q36-c2f-$p.out" "$N/z-q36-m5-z-$p.out"; then same=same; else same=DIFFERENT; fi
        say "[z] Qwen3.6 $p: section 13's binary and this one: $same tokens; $(grep -E "^prompt " "$N/z-q36-m5-z-$p.err" | cut -c1-120)"
    done
    Q4=$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf
    for p in p1 p2 p3; do
        "$E" --model "$Q4" --tokens "$(cat "$N/$p.ids")" --max-new 128 > "$N/z-q4-$p.out" 2> "$N/z-q4-$p.err"
        rc=$?
        python3 - "$N/ref-$p.ids" "$N/z-q4-$p.out" <<'PY' > "$N/z-q4-$p.cmp"
import sys
ref = [int(x) for x in open(sys.argv[1]).read().strip().split(",") if x]
got = [int(x) for x in open(sys.argv[2]).read().strip().split(",") if x.strip().lstrip("-").isdigit()]
same = 0
for a, b in zip(ref, got):
    if a != b:
        break
    same += 1
print(f"{same}/{len(ref)} tokens as llama.cpp's (engine wrote {len(got)})")
PY
        say "[z] Qwen4 $p, no flags: exit $rc, $(cat "$N/z-q4-$p.cmp"); $(grep -E "^prompt " "$N/z-q4-$p.err" | cut -c1-120)"
    done
    say "[z] Qwen4's settings: $(grep "a card of" "$N/z-q4-p1.err" | cut -c1-400)"
)
touch "$N/DONE_Z"
