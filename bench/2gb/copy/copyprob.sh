#!/bin/bash
# copyprob.sh - how likely each model makes the right copy, token by token: copytest.py's prompt for each file (a code block), and the right
# answer fed one token at a time.  DIR/<model>/<file>.tsv (nextprob.cpp); copytest.py prob prints the table.  About ten minutes a model.
W=~/2gbvram; H=$W/copy; E=${BUILD:-$W/i5f}/build/fourgbvram_logits_dump; NV=248320; T=${TREE:-$H/src}; cd $H || exit 1; export PYTHONPATH=$W/pylib
Q36="$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --dense-type q5_k"; Q4="$W/models/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"
g++ -O3 -march=native -std=c++17 -pthread $T/bench/2gb/copy/nextprob.cpp -o nextprob || exit 1
exec 9<>$W/bench.lock
for m in ${MODELS:-q36 q4}; do M=$Q36 tok=qwen36 d=Qwen3.6; [ $m = q4 ] && M=$Q4 tok=qwen4 d=Qwen4
    mkdir -p prob/$d; python3 $T/bench/2gb/copy/copytest.py ids $W/tok/$tok/tokenizer ids-$m || exit 1
    cp ids-$m/*.ids prob/$d/
    flock 9
    for p in ids-$m/*.prompt.ids; do n=$(basename $p .prompt.ids); rm -rf eng; mkdir eng; mkfifo eng/prompt_logits.f32 eng/decode_logits.f32; t0=$SECONDS
        cat eng/prompt_logits.f32 eng/decode_logits.f32 | ./nextprob ids-$m/$n.answer.ids $NV > prob/$d/$n.tsv & c=$!
        $E $M --tokens @$p --decode @ids-$m/$n.answer.ids --out eng --max-context 16384 > eng/out 2> eng/err; rc=$?
        [ $rc = 0 ] || { tail -2 eng/err; : > eng/prompt_logits.f32; : > eng/decode_logits.f32; } 2> /dev/null
        wait $c; echo "$(date +%T) $d $n: engine exit $rc, nextprob exit $?, $(wc -l < prob/$d/$n.tsv) tokens, $((SECONDS - t0)) s"
    done
    flock -u 9
done
rm -rf eng; python3 $T/bench/2gb/copy/copytest.py prob prob/*
