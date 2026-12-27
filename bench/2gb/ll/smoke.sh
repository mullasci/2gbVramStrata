#!/bin/bash
# smoke.sh - ll.sh's parts on the text's first 700 tokens, two or three minutes: is every row recorded, does the recorder leave the engine's
# logits as they are, and do llama.cpp's own parts, given back to it, change nothing
W=~/2gbvram; H=$W/ll; M=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf; Q=/dev/shm/ll-q36q5k.gguf; T=$H/smoke; mkdir -p $T/a $T/b; cd $T || exit 1
exec 9<>$W/bench.lock; flock 9
tr ',' '\n' < $W/i5/e2.ids | grep -v '^$' | head -700 > ids; head -600 ids | paste -sd, > p; tail -100 ids | paste -sd, > d; tail -101 ids | paste -sd, > kl
[ -s $Q ] || python3 $W/i5/densefile.py $M $Q > dense.txt 2>&1 & d=$!
E="$H/build/fourgbvram_logits_dump $M --dense-type q5_k --max-context 16640 --tokens @p --decode @d"
$E --out a > a.out 2> a.err; echo "engine, as E2 ran it: $?"
STRATA_STAGES=$T/e.bin $E --no-graphs --out b > b.out 2> b.err; echo "engine, recorded: $?"
cmp a/decode_logits.f32 b/decode_logits.f32 && cmp a/prompt_logits.f32 b/prompt_logits.f32 && echo "the engine's logits: the same bits"
wait $d; tail -1 dense.txt
L="$H/llayers $Q ids --from 599"; export CUDA_VISIBLE_DEVICES=""
$W/review/kl4/llrefub $Q ids ref.f32 599 512 2> ref.err; echo "llrefub $?"
$L --logits l.f32 --record l.bin 2> l.err; echo "llama $?"; cmp ref.f32 l.f32 && echo "llayers is llrefub's to the bit"
$L --logits ll.f32 --states l.bin 2> ll.err; echo "llama on its own states $?"; cmp l.f32 ll.f32 && echo "own states change nothing"
s=$SECONDS; $L --exact --logits x.f32 --record x.bin 2> x.err; echo "exact $?, $((SECONDS - s)) s"
$L --logits f.f32 --states e.bin --record lf.bin 2> f.err; echo "llama on the engine's inputs $?"; tail -2 f.err
$L --exact --logits g.f32 --states e.bin --also lf.bin --stats s 2> g.err; echo "exact on the engine's inputs $?"; tail -2 g.err
cat b/prompt_logits.f32 b/decode_logits.f32 > e.f32
for x in l x f g; do ../klstream kl 248320 e.f32 e--$x.tsv < $x.f32; ../klstream kl 248320 x.f32 x--$x.tsv < $x.f32; done; ../klstream kl 248320 x.f32 x--e.tsv < e.f32
for t in *--*.tsv; do awk -v t=$t '{k+=$3; a+=$8; b+=$9} END {printf "%s: KL %.5f, nll reference %.4f, this %.4f\n", t, k/NR, -a/(NR-1), -b/(NR-1)}' $t; done
