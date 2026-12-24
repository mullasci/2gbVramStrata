#!/bin/bash
# e2.sh - E2: the engine against llama.cpp, position by position, on 16,384 tokens of code in one context (e2text.py).  The
# engine reads the first 1,024 tokens as a prompt and is fed the other 15,360 one at a time, as it decodes, so that most of what
# it attends to is in the RAM's part of the attention caches; llama.cpp reads all of them on the CPU, in micro-batches of 512
# and once more of 64, which gives its own rounding.  Positions 1,023-16,383 are compared, one run a side:
#   Qwen4 UD-Q4_K_M    llama.cpp with the file as it is and with the matrices that --dense-type q5_k requantizes (q4parts.py)
#   Qwen4 UD-IQ2_XS    against llama.cpp with the same file, and against UD-Q4_K_M as it is: what the smaller file costs
#   Qwen3.6 UD-Q4_K_M  llama.cpp with the file as it is and with the matrices of --dense-type q5_k in Q5_K (densefile.py)
#   Qwen3.6 UD-Q2_K_XL against UD-Q4_K_M as it is, as M4 did on shorter texts
# A run's logits are 15 GB: only the references are kept, on the big disk or here, and each is deleted once it was used;
# klstream.cpp compares the others as they come.  Output: e2/<reference>--<run>.tsv, e2/log.txt; e2sum.py prints the tables.
# Three hours and a half, and 31 GB of disk at most; bench.lock is taken for one pass at a time.  Run e2text.py first; llrefub is
# i3/llrefub.cpp compiled as i3/kl.sh does, and q4parts.py and its convert are review/kl4's.
set -u
W=~/2gbvram; H=$W/i5; K=$W/review/kl4; E=$W/i4r/build/fourgbvram_logits_dump; NV=${NV:-248320}; D=$H/e2; BIG=${BIG:-/mnt/AI-models/2gbvram}
S=/dev/shm/q4parts; Q4=$W/models/Qwen4-35B-A3B; Q36=$W/models/Qwen3.6-35B-A3B
mkdir -p $D && cd $D || exit 1
say() { echo "$(date "+%F %T") $*" | tee -a $D/log.txt; }
g++ -O3 -march=native -std=c++17 -pthread $H/klstream.cpp -o klstream || exit 1
tr ',' '\n' < $H/e2.ids | grep -v '^$' > all.lst
head -1024 all.lst | paste -sd, > prompt.ids; tail -n +1025 all.lst | paste -sd, > decode.ids; tail -n +1024 all.lst | paste -sd, > kl.ids
trap 'rm -rf $S $S.gguf pipe eng *.f32 $BIG/e2-*.f32' EXIT
exec 9<>$W/bench.lock
against() { local r; A=(); for r in "$@"; do A+=("$r" "$(basename "$r" .f32 | sed "s/^e2-//")--$NAME.tsv"); done; }
ll() {      # NAME MODEL MICRO-BATCH KEEP|- REFERENCE...
    NAME=$1; local model=$2 ub=$3 keep=$4 c rc t0; shift 4; against "$@"; rm -f pipe; mkfifo pipe; flock 9; t0=$SECONDS
    if [ "$keep" = - ]; then ./klstream kl.ids $NV "${A[@]}" < pipe 2> $NAME.cmp &
    elif [ $# = 0 ]; then cat pipe > "$keep" &
    else tee "$keep" < pipe | ./klstream kl.ids $NV "${A[@]}" 2> $NAME.cmp & fi
    c=$!; CUDA_VISIBLE_DEVICES="" $K/llrefub $model all.lst pipe 1023 $ub 2> $NAME.err; rc=$?
    [ $rc = 0 ] || : > pipe; wait $c; say "llama.cpp $NAME: exit $rc, compared with ${*:-nothing}: exit $?, $((SECONDS - t0)) s"; flock -u 9; }
engine() {  # NAME "MODEL ARGS" REFERENCE...
    NAME=$1; local args=$2 c rc t0; shift 2; against "$@"; rm -rf eng; mkdir eng; mkfifo eng/prompt_logits.f32 eng/decode_logits.f32; flock 9; t0=$SECONDS
    cat eng/prompt_logits.f32 eng/decode_logits.f32 | ./klstream kl.ids $NV "${A[@]}" 2> $NAME.cmp &
    c=$!; $E $args --tokens @prompt.ids --decode @decode.ids --out eng --max-context 16640 > $NAME.out 2> $NAME.err; rc=$?
    [ $rc = 0 ] || { : > eng/prompt_logits.f32; : > eng/decode_logits.f32; } 2> /dev/null
    wait $c; say "engine $NAME: exit $rc, compared with $*: exit $?, $((SECONDS - t0)) s"; flock -u 9; }
say "start: $(free -g | awk '/Mem/ {print $7}') GB of RAM available, $(df -BG --output=avail . | tail -1) here, $(df -BG --output=avail $BIG | tail -1) on the big disk"
if [ -z "${ONLY:-}" ] || [ "$ONLY" = q4 ]; then
flock 9; (cd $K && python3 q4parts.py $Q4-UD-Q4_K_M-00001-of-00002.gguf $Q4-UD-Q4_K_M-00002-of-00002.gguf $S as-is dense-q5_k) 2>&1 | while read -r l; do say "$l"; done; flock -u 9
ll q4km-512 $S/as-is-00001-of-00003.gguf 512 $BIG/e2-q4km.f32
ll q5k-512 $S/dense-q5_k-00001-of-00003.gguf 512 q5k.f32 $BIG/e2-q4km.f32
ll q5k-64 $S/dense-q5_k-00001-of-00003.gguf 64 - q5k.f32
rm -rf $S
engine q4km-engine "$Q4-UD-Q4_K_M-00001-of-00002.gguf --dense-type q5_k" q5k.f32 $BIG/e2-q4km.f32; rm -f q5k.f32
ll iq2-512 $Q4-UD-IQ2_XS-llama.gguf 512 iq2.f32 $BIG/e2-q4km.f32
ll iq2-64 $Q4-UD-IQ2_XS-llama.gguf 64 - iq2.f32
engine iq2-engine $Q4-UD-IQ2_XS-00001-of-00002.gguf iq2.f32 $BIG/e2-q4km.f32; rm -f iq2.f32 $BIG/e2-q4km.f32
fi
if [ -z "${ONLY:-}" ] || [ "$ONLY" = q36 ]; then
ll q36-512 $Q36-UD-Q4_K_M.gguf 512 q36.f32
ll q36-64 $Q36-UD-Q4_K_M.gguf 64 - q36.f32
flock 9; say "$(python3 $H/densefile.py $Q36-UD-Q4_K_M.gguf $S.gguf 2>&1 | tail -1)"; flock -u 9   # these two came last on 24 December
ll q36q5k-512 $S.gguf 512 $BIG/e2-q36q5k.f32 q36.f32; rm -f $S.gguf
engine q36-engine "$Q36-UD-Q4_K_M.gguf --dense-type q5_k" $BIG/e2-q36q5k.f32 q36.f32; rm -f $BIG/e2-q36q5k.f32
engine q36xl-engine $Q36-UD-Q2_K_XL.gguf q36.f32; rm -f q36.f32
fi
say "done"
