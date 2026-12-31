#!/bin/bash
# c3.sh BUILD - Qwen4's odd answers to m7/c3.ids (3,940 tokens: C++ code, "explain it and list bugs", an empty think block): the model's, the engine's or the
# prompt's?  c3.ids has a line break after the think block, which Qwen4's own chat template does not write; c3own.ids is the same prompt without it.  (The
# template also begins the chat with a line about the reasoning effort, which neither has.)
# For UD-Q4_K_M and UD-Q3_K_XL:
#   llama.cpp on the CPU, the file as it is, writes 128 tokens after both, and says how likely each token of the engine's answers to c3.ids was (llanswer.cpp)
#   the engine without its draft gives its own five likeliest for the tokens of these answers (fourgbvram_logits_dump), the prompt read in batches as always
#   the engine as it is used answers c3own.ids, without --dense-q6-mib and with it: 256 tokens, one run (suite q6-c3); so does UD-IQ2_XS
# About 30 minutes; bench.lock is held for one program at a time.  Results in q6/c3/, tables by c3_tables.py.
set -u
W=~/2gbvram; D=$W/q6/c3; B=$(realpath "$1"); L=$W/llama.cpp; LB=$L/build-sm61/bin; Q4=$W/models/Qwen4-35B-A3B; K=$W/review/kl4; S=/dev/shm/c3parts; P=$W/m7/c3.ids; mkdir -p $D && cd $D || exit 1
export PYTHONPATH=$W/pylib; exec 8<>$W/bench.lock; trap 'rm -rf $S out' EXIT
say() { echo "$(date "+%F %T") $*" | tee -a c3.txt; }
own() { (cd $W/up && ENGINE=$B/strata-fourgbvram ./ebench-locked.sh q6-c3 own/$1 1 $D/c3own.ids --max-new 256 --max-context 40960 $2) >> speed.log 2>&1; say "engine, c3own, $1: $(tail -n 1 speed.log)"; cp "$(ls -t $W/results/raw/q6-c3-own_$1-r1-*.out | head -n 1)" own-$1.ids; }
[ "$(tr ',' '\n' < $P | tail -n 2 | xargs)" = "248069 198" ] || { say "c3.ids does not end as expected"; exit 1; }
sed 's/,198$//' $P > c3own.ids; cp $P c3.ids
flock 8; g++ -O2 -std=c++17 -I $L/include -I $L/ggml/include $W/q6/llanswer.cpp -o llanswer -L $LB -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,$LB || exit 1; flock -u 8
for m in ${FILES:-q4km xl}; do
    case $m in q4km) F=UD-Q4_K_M ;; xl) F=UD-Q3_K_XL ;; *) say "no such file: $m"; exit 1 ;; esac; export MODEL=$Q4-$F-00001-of-00002.gguf
    A=(); for o in "" -q6; do f=$(ls -t $W/results/raw/q6-speed-$m${o}_c3_draft-r*.out 2> /dev/null | head -n 1); [ -n "$f" ] && cp "$f" $m$o.ids && A+=($m$o); done
    flock 8; t0=$SECONDS; [ "$(free -g | awk '/Mem/ {print $7}')" -gt 45 ] || { say "too little RAM is free"; exit 1; }
    (cd $K && python3 q4parts.py $MODEL $Q4-$F-00002-of-00002.gguf $S as-is) > $m.parts 2>&1 || { say "$m: the parts were not made: $(tail -n 1 $m.parts)"; exit 1; }
    G=$S/as-is-00001-of-00003.gguf; export CUDA_VISIBLE_DEVICES=""
    ./llanswer $G 16 try.tsv $W/m5/p1.ids > $m-try.out 2> $m-try.err || { say "llanswer does not work: $(tail -n 1 $m-try.err)"; exit 1; }
    ./llanswer $G 128 $m.tsv c3.ids$(printf ":%s.ids" "${A[@]}") c3own.ids > $m-llama.out 2> $m.err; say "llama.cpp $F: exit $?, $((SECONDS - t0)) s"; unset CUDA_VISIBLE_DEVICES; rm -rf $S; flock -u 8; sleep 3
    awk -F'\t' '$1 == "c3" {print $2}' $m-llama.out > $m-llama.ids; awk -F'\t' '$1 == "c3own" {print $2}' $m-llama.out > own-$m-llama.ids
    flock 8; for a in $m-llama "${A[@]}"; do rm -rf out; mkdir out; O="--dense-type q5_k"; [ $a = $m-q6 ] && O="$O --dense-q6-mib 62"
        $B/fourgbvram_logits_dump $MODEL $O --tokens @c3.ids --decode @$a.ids --max-context 40960 --out out > $a.engine 2> $a.engine.err; say "engine without the draft, $a: exit $?"; rm -rf out; done
    own $m "--dense-type q5_k"; own $m-q6 "--dense-type q5_k --dense-q6-mib 62"; flock -u 8; sleep 3
done
export MODEL=$Q4-UD-IQ2_XS-00001-of-00002.gguf; flock 8; own iq2 ""; flock -u 8; say done
