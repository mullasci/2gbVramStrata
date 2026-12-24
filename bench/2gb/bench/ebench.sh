#!/bin/bash
# ebench.sh SUITE TEST RUN IDS-FILE ENGINE-ARGS... - one strata-fourgbvram process (greedy) on Qwen3.6 UD-Q2_K_XL
# (MODEL=FILE for another), the prompt's token ids read from IDS-FILE, STRATA_VRAM_DUMP=1, the card's use sampled every
# 50 ms (ENGINE=FILE for another binary).  Stored by record.py as lbench.sh's runs are: tps is the decode rate the engine reports; the prompt rate, the
# experts in VRAM, the guesses, the VRAM breakdown and the answer's ids go to the record's extra (eparse.py), and so do two
# signs of a disturbed run: what the process read from the disk (disk_mib; hundreds of MiB say the model's file was not all
# in the page cache) and how many CPU threads the machine's other programs kept busy meanwhile (others).
suite=$1 test=$2 run=$3 ids=$4; shift 4
W=~/2gbvram; R=$W/results; mkdir -p "$R/raw"
# one timed run on the box at a time, whichever session or script starts it: builds take the same lock
exec 9>"$W/bench.lock"; flock 9
E=${ENGINE:-$W/2gbVramStrata/build-sm61/strata-fourgbvram}
M=${MODEL:-$W/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf}
tag="$suite-$test-r$run-$(echo "$*" | md5sum | cut -c1-6)"; tag=${tag//\//_}
base=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 50 > "$R/raw/$tag.vram" &
mon=$!
sleep 0.2
busy() { awk '{ print $2 + $3 + $4; exit }' /proc/stat; }   # the CPU time of everything on the machine so far, in 1/100 s
c0=$(busy); t0=$(date +%s%N)
STRATA_VRAM_DUMP=1 /usr/bin/time -f '%I %U %S %e' -o "$R/raw/$tag.io" "$E" --model "$M" --tokens "$(cat "$ids")" "$@" > "$R/raw/$tag.out" 2> "$R/raw/$tag.err"
rc=$?
t1=$(date +%s%N); echo $(( $(busy) - c0 )) >> "$R/raw/$tag.io"
kill $mon; wait $mon 2>/dev/null
peak=$(sort -n "$R/raw/$tag.vram" | tail -1)
gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)
python3 "$W/bench/eparse.py" "$suite" "$test" "$run" "$rc" "$(( peak - base ))" "$(( (t1 - t0) / 1000000 ))" \
    "$R/raw/$tag" "$gov" "$(basename "$M")" "$*" "$(basename "$ids")" | python3 "$W/bench/record.py"
echo "$tag: exit $rc, peak $(( peak - base )) MiB over idle"
