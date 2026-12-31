#!/bin/bash
# --dense-q6-mib: the smallest dense matrices in Q6_K instead of Q5_K where the card has room, 30 December.   q6.sh BUILD OLD TREE     PARTS chooses.
#   BUILD   the build folder of the engine with the option     OLD   the one before it (up/dbuild)     TREE   the source whose server and gate to use
#   bits    BUILD without the option against OLD: the same logits for 1,024 tokens read and 16 fed, Qwen4 UD-Q3_K_XL and Qwen3.6; then with it, the
#           matrices it picks and the card's peak (suite q6-try)                                                                          6 min
#   dist    16,384 tokens of code as in i5/e2.sh, positions 1,023 to 16,383: llama.cpp with Qwen4 UD-Q4_K_M as it is, the reference (made again, 15 GB on
#           the big disk; the part clean removes it), then the engine with the option, Qwen4 UD-Q4_K_M and UD-Q3_K_XL; Qwen3.6 against its kept
#           reference.  One run a pass: a pass gives the same bits every time.  RUNS chooses the passes                                   60 min
#   speed   3 runs each without the option and with it in turn (suite q6-speed): p1, p2, p3 with the draft and p1 without, prompts of 2,541 and 3,940
#           tokens, 128 tokens each; a round of a file begins with taking the other models' files out of the page cache, reading the whole file and a
#           run that is not counted                                                                                                       50 min
#           (rounds 1 to 3 had only that run, round 4 not the first step, and five of them read 48 to 1,177 MiB from the disk.  ROUNDS=4 WITH=no, and
#           FILES=q4km ROUNDS=5 with WITH=no and with WITH=only, stand in for them)
#   gate    the quality gate with the option, the three files                                                                             30 min
#   tools   the gate's tool_loop prompt at nine shares of the experts on the processor, Qwen4's files with the option (tools.sh)          12 min
#   long    Qwen4 UD-Q4_K_M with the option reads a prompt of 119,960 tokens, with a context of 131,072, and writes 128 tokens (q3/long.py; suite q3-long): one
#           run, the lock held for all of it                                                                                              30 min
# Qwen4's files get 62 MiB more (180 of the 250 matrices), Qwen3.6 has room for 19 (140).  bench.lock is held for one pass at a time.  Log q6.txt.
set -u
W=~/2gbvram; D=$W/q6; B=$(realpath "$1") O=$(realpath "$2") R=$(realpath "$3"); BIG=/mnt/AI-models/2gbvram; NV=248320
Q4=$W/models/Qwen4-35B-A3B; Q36=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf; K=$W/review/kl4; S=/dev/shm/q6parts; REF=$BIG/q6-q4km.f32; mkdir -p $D && cd $D || exit 1
export PYTHONPATH=$W/pylib; exec 8<>$W/bench.lock
say() { echo "$(date "+%F %T") $*" | tee -a q6.txt; }
trap 'rm -rf $S eng a b' EXIT
cfg() {   # NAME: q4km, xl or q36, and -q6 with the option
    case $1 in q4km*) export MODEL=$Q4-UD-Q4_K_M-00001-of-00002.gguf; T=$REF P=q4km M=62 ;; xl*) export MODEL=$Q4-UD-Q3_K_XL-00001-of-00002.gguf; T=$REF P=q4km M=62 ;;
        q36*) export MODEL=$Q36; T=$W/i5/keep/q36.f32 P=q36 M=19 ;; *) say "no such run: $1"; exit 1 ;; esac
    A="--dense-type q5_k"; case $1 in *-q6) A="$A --dense-q6-mib $M" ;; esac; }
run() { (cd $W/up && ENGINE=$B/strata-fourgbvram ./ebench-locked.sh "$@") >> speed.log 2>&1; }
dump() { local e=$1 o=$2; rm -rf $o; mkdir $o; $e/fourgbvram_logits_dump $MODEL $A --tokens @prompt.ids --decode @few.ids --out $o --max-context 16640 > $o.out 2> $o.err || say "$o: exit $?: $(tail -n 1 $o.err)"; }
pass() { local n=$1 c rc t0; cfg $n; rm -rf eng; mkdir eng; mkfifo eng/prompt_logits.f32 eng/decode_logits.f32; flock 8; t0=$SECONDS
    cat eng/prompt_logits.f32 eng/decode_logits.f32 | $W/ll/klstream kl.ids $NV $T $P--$n.tsv 2> $n.cmp & c=$!
    $B/fourgbvram_logits_dump $MODEL $A --tokens @prompt.ids --decode @decode.ids --out eng --max-context 16640 > $n.out 2> $n.err; rc=$?
    [ $rc = 0 ] || { : > eng/prompt_logits.f32; : > eng/decode_logits.f32; } 2> /dev/null
    wait $c; say "engine $n: exit $rc, compared: $?, $((SECONDS - t0)) s; $(grep -o "dense-q6-mib.*" $n.err)"; rm -rf eng; flock -u 8; sleep 3; }
cp $W/i5/e2/{prompt,decode,kl}.ids $W/i5/e2/all.lst .; cut -d, -f1-16 decode.ids > few.ids
for p in ${PARTS:-bits dist}; do say "$p"; case $p in
bits) for m in xl q36; do cfg $m; flock 8; dump $O a; dump $B b
          for f in prompt decode; do [ -s a/${f}_logits.f32 ] && cmp a/${f}_logits.f32 b/${f}_logits.f32 || { say "$m: the $f's logits differ without the option"; exit 1; }; done
          say "$m: the same $(stat -c %s a/decode_logits.f32 b/decode_logits.f32 | sort -u | tr '\n' ' ')bytes without the option"; flock -u 8; sleep 3; done
      for m in xl-q6 q36-q6 q4km-q6; do cfg $m; flock 8; run q6-try $m/p1 1 $W/m5/p1.ids --max-new 64 $A; run q6-try $m/plong 1 $W/prompts/plong.ids --max-new 32 --max-context 40960 $A
          grep -ho "dense-q6-mib [0-9]*:.*" $(ls -t $W/results/raw/q6-try-${m}_p1-r1-*.err | head -n 1) | sed "s/^/$m: /" | tee -a q6.txt; flock -u 8; sleep 3; done
      tail -n 40 speed.log | grep -E "q6-try|exit|error" | tail -n 8 ;;
dist) [ "$(df -BG --output=avail $BIG | tail -n 1 | tr -dc 0-9)" -gt 40 ] || { say "the big disk is too full"; exit 1; }
      flock 8; [ "$(free -g | awk '/Mem/ {print $7}')" -gt 45 ] || { say "too little RAM is free"; exit 1; }
      t0=$SECONDS; (cd $K && python3 q4parts.py $Q4-UD-Q4_K_M-00001-of-00002.gguf $Q4-UD-Q4_K_M-00002-of-00002.gguf $S as-is) >> parts.log 2>&1
      CUDA_VISIBLE_DEVICES="" $K/llrefub $S/as-is-00001-of-00003.gguf all.lst $REF 1023 512 2> ref.err; rc=$?; rm -rf $S; say "llama.cpp UD-Q4_K_M: exit $rc, $((SECONDS - t0)) s"; flock -u 8; sleep 3; [ $rc = 0 ] || exit 1
      for m in ${RUNS:-q4km-q6 xl-q6 q36-q6}; do pass $m; done ;;
more) for m in $RUNS; do pass $m; done ;;
speed) for m in ${FILES:-xl q4km q36}; do pre=$W/m5; [ $m = q36 ] && pre=$W/prompts
         for r in ${ROUNDS:-1 2 3}; do flock 8; cfg $m; python3 $W/rows/drop.py $(ls $W/models/*.gguf | grep -vF "${MODEL%-0000?-of*}"); cat ${MODEL/-00001-of/-0000?-of} > /dev/null; $B/strata-fourgbvram --model $MODEL $A --tokens @$W/prompts/plong.ids --max-new 4 > warm.out 2> warm.err || { say "$m: the engine does not start: $(tail -n 1 warm.err)"; exit 1; }
           v=("" -q6); [ $r = 2 ] && v=(-q6 ""); case ${WITH:-both} in no) v=("") ;; only) v=(-q6) ;; esac
           for o in "${v[@]}"; do cfg $m$o; for q in p1 p2 p3; do run q6-speed $m$o/$q/draft $r $pre/$q.ids --max-new 128 $A; done; run q6-speed $m$o/p1/plain $r $pre/p1.ids --max-new 128 $A --no-draft
             run q6-speed $m$o/plong/draft $r $W/prompts/plong.ids --max-new 128 --max-context 40960 $A; run q6-speed $m$o/c3/draft $r $W/m7/c3.ids --max-new 128 --max-context 40960 $A; done
           flock -u 8; sleep 3; done; say "$m: speed done"; done ;;
gate) for g in ${GATES:-q4-q3xl-q6 q4-q4km-q6 q4km-q5k-q6}; do TREE=$R bash $W/bench/gate_build.sh q6 $g; tail -n 2 gate/log.txt | tee -a q6.txt; done ;;
tools) for m in xl-q6 q4km-q6; do cfg $m; TREE=$R bash $D/tools.sh $B/strata-fourgbvram $m $MODEL $A | tee -a q6.txt; done ;;
long) [ "$B" = "$(realpath $D)/build" ] || { say "long needs the engine in $D/build"; exit 1; }
      cfg q4km-q6; flock 8; python3 $W/rows/drop.py $(ls $W/models/*.gguf | grep -vF "${MODEL%-0000?-of*}"); cat ${MODEL/-00001-of/-0000?-of} > /dev/null
      python3 $W/rows/nolock.py $W/q3/long.py q6 q4km-q6 2>&1 | tee -a q6.txt; flock -u 8 ;;
clean) rm -f $REF; say "the reference is removed" ;;
esac; done; say done
