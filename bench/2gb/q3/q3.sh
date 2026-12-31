#!/bin/bash
# Qwen4 UD-Q3_K_XL beside UD-IQ2_XS with the engine as decided on 29 December: speed and quality.   q3.sh BUILD TREE     PARTS chooses.  Log q3.txt.
# MODELS chooses the files (xl iq2; q4km is UD-Q4_K_M), GATES the gates (q4-q3xl).  UD-Q4_K_M, 30 December:   PARTS="speed gate" MODELS=q4km GATES=q4-q4km
#   BUILD   the engine's build folder (strata-fourgbvram, fourgbvram_logits_dump)     TREE   the source whose server and gate to use
#   speed   3 runs each, a model at a time after a run that brings its file into the page cache (suite q3-speed): p1, p2, p3 with the draft and without,
#           128 tokens; prompts of 2,541 and 3,940 tokens, 128 tokens; one of 31,960, 64 tokens                                          60 min
#   dist    16,384 tokens of code as in i5/e2.sh, positions 1,023 to 16,383: llama.cpp with UD-Q4_K_M as it is, the reference (made again,
#           15 GB on the big disk, removed at the end), then the engine with each file.  One run a pass: a pass gives the same bits every time   55 min
#   gate    the quality gate, UD-Q3_K_XL (UD-IQ2_XS had it on 29 December with this build)                                              15 min
# UD-Q3_K_XL and UD-Q4_K_M fit the card only with --dense-type q5_k; UD-IQ2_XS needs no flag.  bench.lock is held for one round of a model's runs, 5 to 7
# minutes, so that other tests get their turn; each round begins with a run that is not counted (xl and iq2 had one for all three rounds).
set -u
W=~/2gbvram; D=$W/q3; B=$(realpath "$1") R=$(realpath "$2"); E=$B/strata-fourgbvram; L=$B/fourgbvram_logits_dump; BIG=/mnt/AI-models/2gbvram; NV=248320
Q4=$W/models/Qwen4-35B-A3B; K=$W/review/kl4; S=/dev/shm/q3parts; REF=$BIG/q3-q4km.f32; mkdir -p $D && cd $D || exit 1
export PYTHONPATH=$W/pylib ENGINE=$E; exec 8<>$W/bench.lock
say() { echo "$(date "+%F %T") $*" | tee -a q3.txt; }
trap 'rm -rf $S $REF eng' EXIT
model() { case $1 in xl) export MODEL=$Q4-UD-Q3_K_XL-00001-of-00002.gguf; A="--dense-type q5_k" ;; iq2) export MODEL=$Q4-UD-IQ2_XS-00001-of-00002.gguf; A="" ;;
    q4km) export MODEL=$Q4-UD-Q4_K_M-00001-of-00002.gguf; A="--dense-type q5_k" ;; *) say "no such model: $1"; exit 1 ;; esac; }
warm() { $E --model $MODEL $A --tokens @$W/prompts/plong.ids --max-new 4 > warm-$1.out 2> warm-$1.err || { say "$1: the engine does not start: $(tail -n 2 warm-$1.err | tr '\n' ' ')"; exit 1; }; }
run() { (cd $W/up && ./ebench-locked.sh q3-speed "$@") >> speed.log 2>&1; }
engine() { local n=$1 c rc t0=$SECONDS; model $n; rm -rf eng; mkdir eng; mkfifo eng/prompt_logits.f32 eng/decode_logits.f32
    cat eng/prompt_logits.f32 eng/decode_logits.f32 | $W/ll/klstream kl.ids $NV $REF q4km--$n.tsv 2> $n.cmp & c=$!
    $L $MODEL $A --tokens @prompt.ids --decode @decode.ids --out eng --max-context 16640 > $n.out 2> $n.err; rc=$?
    [ $rc = 0 ] || { : > eng/prompt_logits.f32; : > eng/decode_logits.f32; } 2> /dev/null
    wait $c; say "engine $n: exit $rc, compared: $?, $((SECONDS - t0)) s"; rm -rf eng; }
for p in ${PARTS:-speed dist gate}; do say "$p"; case $p in
speed) for m in ${MODELS:-xl iq2}; do model $m
         for r in 1 2 3; do flock 8; warm $m
           for q in p1 p2 p3; do run $m/$q/draft $r $W/m5/$q.ids --max-new 128 $A; run $m/$q/plain $r $W/m5/$q.ids --max-new 128 $A --no-draft; done
           run $m/plong/draft $r $W/prompts/plong.ids --max-new 128 --max-context 40960 $A; run $m/c3/draft $r $W/m7/c3.ids --max-new 128 --max-context 40960 $A; flock -u 8; sleep 3; done; say "$m: short and middle prompts done"
         for r in 1 2 3; do flock 8; warm $m; run $m/a32000/draft $r $W/m7/a32000.ids --max-new 64 --max-context 40960 $A; flock -u 8; sleep 3; done; say "$m: 32,000 tokens done"; done ;;
dist)  cp $W/i5/e2/{prompt,decode,kl}.ids $W/i5/e2/all.lst .
       [ "$(df -BG --output=avail $BIG | tail -n 1 | tr -dc 0-9)" -gt 40 ] || { say "the big disk is too full"; exit 1; }
       flock 8; [ "$(free -g | awk '/Mem/ {print $7}')" -gt 45 ] || { say "too little RAM is free"; exit 1; }
       t0=$SECONDS; (cd $K && python3 q4parts.py $Q4-UD-Q4_K_M-00001-of-00002.gguf $Q4-UD-Q4_K_M-00002-of-00002.gguf $S as-is) >> parts.log 2>&1
       CUDA_VISIBLE_DEVICES="" $K/llrefub $S/as-is-00001-of-00003.gguf all.lst $REF 1023 512 2> ref.err; rc=$?; rm -rf $S; say "llama.cpp UD-Q4_K_M: exit $rc, $((SECONDS - t0)) s"; flock -u 8; [ $rc = 0 ] || exit 1
       for m in ${MODELS:-xl iq2}; do flock 8; engine $m; flock -u 8; sleep 3; done; rm -f $REF ;;
gate)  mkdir -p $W/dec; ln -sfn $B $W/dec/build; for g in ${GATES:-q4-q3xl}; do TREE=$R bash $W/bench/gate_build.sh dec $g; tail -n 2 $W/dec/gate/log.txt | tee -a q3.txt; done ;;
esac; done; say done
