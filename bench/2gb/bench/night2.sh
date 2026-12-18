#!/bin/bash
# night2.sh - after night.sh (waits for night/DONE), one after another:
#   1. parity   the M0 build: MTP draft (window 2) against none with every routed expert on the CPU and the split
#               frozen (--no-gpu-experts --reproducible), where the engine's docs say the answers are the same tokens
#   2. rebuild  strata-fourgbvram with the smaller reserve floor on cards under 3 GiB (engine.cpp reserve_floor_mib());
#               the M0 binary is kept as bin/strata-fourgbvram.m0
#   3. reserve  the new build, MTP draft (window 2), --vram-reserve-mib 256 / 128 / 96 / 64, three short prompts and
#               the long one
# Every test 3 times, each run in its own process, the rounds interleaved.  Log: night2/log.txt; tables:
# night2/results.md; then night2/DONE (or FAILED).
set -u
W=~/2gbvram; N=$W/night2; LOG=$N/log.txt
mkdir -p "$N" "$W/bin"; rm -f "$N/DONE" "$N/FAILED"
say() { echo "$(date "+%F %T") $*" | tee -a "$LOG" >&2; }
fail() { say "FAILED: $*"; echo "$*" > "$N/FAILED"; exit 1; }
cd "$W" || exit 1
say "waiting for night.sh"
until [ -f "$W/night/DONE" ]; do
    pgrep -f "^bash /home/mullasci/2gbvram/bench/night.sh" > /dev/null || [ -f "$W/night/DONE" ] || fail "night.sh ended without DONE"
    sleep 60
done
E=bench/ebench.sh
ENG="--max-context 4096 --prompt-batch 16 --stage-mib 32 --kv q8_0"

say "1. parity: draft against no draft, every expert on the CPU, frozen"
for run in 1 2 3; do
    for p in p1 p2 p3; do
        $E parity "$p/draft-w2" $run prompts/$p.ids --threads 10 --max-new 128 $ENG --window 2 --no-gpu-experts --reproducible
        $E parity "$p/no-draft" $run prompts/$p.ids --threads 10 --max-new 128 $ENG --no-draft --window 1 --no-gpu-experts --reproducible
    done
done >> "$LOG" 2>&1

say "2. rebuild with the reserve floor change"
cp -p 2gbVramStrata/build-sm61/strata-fourgbvram bin/strata-fourgbvram.m0
t0=$(date +%s)
cmake --build 2gbVramStrata/build-sm61 --target strata-fourgbvram -j 10 >> "$LOG" 2>&1 || fail "build (see log.txt)"
say "built in $(( $(date +%s) - t0 )) s"

say "3. reserve: 256 / 128 / 96 / 64 MiB"
for run in 1 2 3; do
    for r in 256 128 96 64; do
        for p in p1 p2 p3; do
            $E reserve "$p/r$r" $run prompts/$p.ids --threads 10 --max-new 128 $ENG --window 2 --vram-reserve-mib $r
        done
        $E reserve "plong/r$r" $run prompts/plong.ids --threads 10 --max-new 64 $ENG --window 2 --vram-reserve-mib $r
    done
done >> "$LOG" 2>&1

{
echo "# After the night: answers with and without the MTP draft, and the reserve floor (strata-fourgbvram, GTX 1050)"
echo
echo "Every test 3 times, each run in its own process, the rounds interleaved.  parity: the M0 build; reserve: the"
echo "build with the smaller reserve floor.  Peak VRAM: the card's whole use sampled every 50 ms, less its idle use."
python3 bench/summary.py parity reserve
} > "$N/results.md" 2>> "$LOG"
say "done"
touch "$N/DONE"
