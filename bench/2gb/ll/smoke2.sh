#!/bin/bash
# smoke2.sh - llayers --errors on smoke.sh's 700 tokens (after it): no error put in must change nothing, and all of the engine's errors put in
# must give the exact parts on the engine's own inputs (g) again: each part then meets the inputs the engine had
W=~/2gbvram; H=$W/ll; Q=/dev/shm/ll-q36q5k.gguf; cd $H/smoke || exit 1; exec 9<>$W/bench.lock; flock 9; export CUDA_VISIBLE_DEVICES=""
L="$H/llayers $Q ids --from 599 --exact"
$L --logits r.f32 --states e.bin --record r.bin 2> r.err; echo "exact on the engine's inputs, recorded: $?"; cmp r.f32 g.f32 && echo "as before to the bit"
$L --logits i0.f32 --errors r.bin r.bin --kinds gax 2> i0.err; echo "no error: $?"; cmp i0.f32 x.f32 && echo "no error changes nothing"
for k in gax g a x; do $L --logits i.f32 --errors e.bin r.bin --kinds $k 2> i-$k.err; echo "errors of $k: $?"
    for y in x g; do ../klstream kl 248320 $y.f32 $y--i$k.tsv < i.f32; awk -v t="$y against errors of $k" '{k+=$3; if ($3 > m) m=$3} END {printf "%s: KL mean %.7f, largest %.7f\n", t, k/NR, m}' $y--i$k.tsv; done; done
rm -f i.f32 i0.f32 r.f32
