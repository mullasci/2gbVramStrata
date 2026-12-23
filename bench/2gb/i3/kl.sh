#!/bin/bash
# item 3: Qwen4 UD-IQ2_XS against llama.cpp, position by position, on p4k.ids (4,096 tokens of source code), and
# llama.cpp against itself, read in micro-batches of 512 and of 64: its own rounding, the yardstick.
#   kl.sh past    3,072 tokens read as a prompt, the next 1,024 fed one at a time: all past the indexer's 2,051 positions
#   kl.sh dense   the first 2,048 tokens, 1,024 read and 1,024 fed: every attention layer still dense
# The engines: ag/build ("before") and i3/build ("after"), each with fourgbvram_logits_dump built.  Needs 7 GB of disk.
# Output: kl/<span>/*.tsv (klpos.cpp's rows) and klsum.py's table.
set -u
W=~/2gbvram; H=$W/i3; L=$W/llama.cpp; B=$L/build-sm61/bin; NV=248320; SPAN=${1:-past}; D=$H/kl/$SPAN
case $SPAN in past) N=4096;; dense) N=2048;; *) echo "past or dense"; exit 2;; esac
READ=$((N - 1024)); mkdir -p "$D"; cd "$D" || exit 1
g++ -O2 -std=c++17 -I $L/include -I $L/ggml/include $H/llrefub.cpp -o llrefub -L $B -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,$B || exit 1
g++ -O2 -std=c++17 -pthread $H/klpos.cpp -o klpos || exit 1
tr ',' '\n' < $H/p4k.ids | grep -v '^$' | head -$N > all.lst
head -$READ all.lst | paste -sd, > prompt.ids
tail -n +$((READ + 1)) all.lst | paste -sd, > decode.ids
tail -n +$READ all.lst | paste -sd, > kl.ids          # the compared rows' tokens, the first one the prompt's last
exec 9<>$W/bench.lock; flock 9
for ub in 512 64; do                                  # the CPU: this GGUF's card run is not what is compared
    CUDA_VISIBLE_DEVICES="" ./llrefub $W/models/Qwen4-35B-A3B-UD-IQ2_XS-llama.gguf all.lst ref$ub.f32 $((READ - 1)) $ub 2> ref$ub.err || exit 1
done
for b in ag i3; do
    mkdir -p $b
    $W/$b/build/fourgbvram_logits_dump $W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf --tokens @prompt.ids \
        --decode @decode.ids --out $b --max-context 4200 > $b/out 2> $b/err || exit 1
    cat $b/prompt_logits.f32 $b/decode_logits.f32 > $b.f32 && rm $b/prompt_logits.f32 $b/decode_logits.f32
done
for p in "ref512 ref64" "ref512 ag" "ref512 i3" "ref64 ag" "ref64 i3" "ag i3"; do
    set -- $p; ./klpos $1.f32 $2.f32 kl.ids $NV > $1-$2.tsv || exit 1
done
rm -f ./*.f32
python3 $H/klsum.py "$D"
