#!/bin/bash
# ll.sh - Qwen3.6 UD-Q4_K_M with the engine's Q5_K weights on E2's 16,384 tokens (i5/e2.sh), the engine and llama.cpp layer by layer:
#   x  llama.cpp's graph with exact products (llayers --exact): the yardstick; its logits are kept while this runs
#   e  the engine, with what each part of each layer adds recorded (16 GB on the big disk while this runs)
#   l  llama.cpp as it is
#   f  llama.cpp on the engine's inputs, every part of every layer; recorded too
#   g  the exact products on the engine's inputs: each part's error, the engine's and llama.cpp's, on the same inputs (stats.tsv, stats.f32)
#   d  the engine, every token by itself: no prompt read in batches
#   b  the engine's prompt read of the whole text, in batches, recorded; bx: the exact products on its inputs (statsb), whose output is the read's own
#   p  the exact products, with the engine's values (e) at the first 1,023 positions alone: what its prompt read does to what comes after
#   r  g again, recorded: the exact parts on the engine's inputs, so that e less r is the engine's error
#   ig ia ix  the exact products on their own inputs, with the engine's error put on what the GDN (ig), attention (ia) or experts' parts (ix) add
#   s1 s2 ...  as ig, for all the parts, each part's error with a sign of its own drawn from this seed
# Each against q36.f32 (llama.cpp with the file as it is, i5/e2c.sh's reference) and x.  PARTS chooses.  About an hour and a half; log ll.txt.
set -u
W=~/2gbvram; H=$W/ll; M=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf; Q=/dev/shm/ll-q36q5k.gguf; B=/mnt/AI-models/2gbvram/ll; D=$H/out; NV=248320; REF=$W/i5/keep/q36.f32
mkdir -p $D $B; cd $D || exit 1; say() { echo "$(date "+%F %T") $*"; }
exec 9<>$W/bench.lock
paste -sd, $W/i5/e2/all.lst > all.ids; head -2 $W/i5/e2/all.lst | paste -sd, > two.ids; tail -n +3 $W/i5/e2/all.lst | paste -sd, > rest.ids
for f in all.lst prompt.ids decode.ids kl.ids; do cp $W/i5/e2/$f .; done
flock 9; [ -s $Q ] || python3 $W/i5/densefile.py $M $Q > dense.txt 2>&1; flock -u 9; [ -s $Q ] || exit 1
ll() { local name=$1 c rc t0; shift; rm -f pipe-$name; mkfifo pipe-$name; flock 9; t0=$SECONDS
    if [ $name = x ]; then tee $B/x.f32 < pipe-x | ../klstream kl.ids $NV $REF q36--x.tsv 2> x.cmp & else ../klstream kl.ids $NV $REF q36--$name.tsv $B/x.f32 x--$name.tsv < pipe-$name 2> $name.cmp & fi; c=$!
    CUDA_VISIBLE_DEVICES="" ../llayers $Q all.lst --from 1023 --logits pipe-$name "$@" 2> $name.err; rc=$?; [ $rc = 0 ] || : > pipe-$name
    wait $c; say "$name: exit $rc, compared: $?, $((SECONDS - t0)) s"; rm -f pipe-$name; flock -u 9; }
for p in ${PARTS:-x e l f g}; do case $p in
    x) ll x --exact ;;
    l) ll l ;;
    f) ll f --states $B/e.bin --record $B/f.bin ;;
    g) ll g --exact --states $B/e.bin --also $B/f.bin --stats stats ;;
    p) ll p --exact --states $B/e.bin --until 1023 ;;
    r) ll r --exact --states $B/e.bin --record $B/r.bin; cmp q36--r.tsv q36--g.tsv && say "r: the same lines as g" ;;
    ig|ia|ix) ll $p --exact --errors $B/e.bin $B/r.bin --kinds ${p#i} ;;
    s[1-9]*) ll $p --exact --errors $B/e.bin $B/r.bin --kinds gax --signs ${p#s} ;;
    bx) ll bx --exact --states $B/b.bin --stats statsb ;;
    b) flock 9; t0=$SECONDS; mkdir -p b; STRATA_STAGES=$B/b.bin ../build/fourgbvram_logits_dump $M --dense-type q5_k --no-graphs --tokens @all.ids --out b --max-context 16640 > b.out 2> b.err; say "b: exit $?, $((SECONDS - t0)) s"; flock -u 9 ;;
    d) flock 9; t0=$SECONDS; rm -rf eng; mkdir eng; mkfifo eng/prompt_logits.f32 eng/decode_logits.f32
       { cat eng/prompt_logits.f32; cat eng/decode_logits.f32; } | tail -c +$((1022 * NV * 4 + 1)) | ../klstream kl.ids $NV $REF q36--d.tsv $B/x.f32 x--d.tsv 2> d.cmp & c=$!
       ../build/fourgbvram_logits_dump $M --dense-type q5_k --tokens @two.ids --decode @rest.ids --out eng --max-context 16640 > d.out 2> d.err; rc=$?
       [ $rc = 0 ] || { : > eng/prompt_logits.f32; : > eng/decode_logits.f32; } 2> /dev/null
       wait $c; say "d: exit $rc, compared: $?, $((SECONDS - t0)) s"; rm -rf eng; flock -u 9 ;;
    e) flock 9; t0=$SECONDS; rm -rf eng; mkdir eng; mkfifo eng/prompt_logits.f32 eng/decode_logits.f32
       cat eng/prompt_logits.f32 eng/decode_logits.f32 | ../klstream kl.ids $NV $REF q36--e.tsv $B/x.f32 x--e.tsv 2> e.cmp & c=$!
       STRATA_STAGES=$B/e.bin ../build/fourgbvram_logits_dump $M --dense-type q5_k --no-graphs --tokens @prompt.ids --decode @decode.ids --out eng --max-context 16640 > e.out 2> e.err; rc=$?
       [ $rc = 0 ] || { : > eng/prompt_logits.f32; : > eng/decode_logits.f32; } 2> /dev/null
       wait $c; say "e: exit $rc, compared: $?, $((SECONDS - t0)) s; $(cmp q36--e.tsv $W/i5/e2/q36--q36-engine.tsv > /dev/null && echo "the same lines as on 24 December" || echo "OTHER lines than on 24 December")"; rm -rf eng; flock -u 9 ;;
esac; done
say "ll done"
