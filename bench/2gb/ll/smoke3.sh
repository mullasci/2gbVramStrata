#!/bin/bash
# smoke3.sh - llayers --signs on smoke.sh's 700 tokens (after smoke2.sh): seed 0 must be the run without --signs to the bit, and
# seed 1 another one.  Exit 0 if both hold
W=~/2gbvram; H=$W/ll; Q=/dev/shm/ll-q36q5k.gguf; cd $H/smoke || exit 1; exec 9<>$W/bench.lock; flock 9; export CUDA_VISIBLE_DEVICES=""; bad=0
L="$H/llayers $Q ids --from 599 --exact --errors e.bin r.bin --kinds gax"
$L --logits i.f32 2> i.err || bad=1; $L --logits i0.f32 --signs 0 2> i0.err || bad=1; $L --logits i1.f32 --signs 1 2> i1.err || bad=1
cmp i.f32 i0.f32 && echo "seed 0 changes nothing" || bad=1
cmp -s i.f32 i1.f32 && { echo "seed 1 changes nothing: wrong"; bad=1; }; grep signs i1.err
for f in i i1; do ../klstream kl 248320 x.f32 x--$f.tsv < $f.f32; awk -v t="exact against $f" '{k+=$3} END {printf "%s: KL mean %.7f\n", t, k/NR}' x--$f.tsv; done
rm -f i.f32 i0.f32 i1.f32; exit $bad
