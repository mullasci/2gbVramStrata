#!/bin/bash
# e2c.sh - E2's text through the engine twice more, with Qwen3.6 (e2.sh): is its perplexity 3.4% above llama.cpp's with the same
# weights because its attention caches hold 8 bits a value, or is that one draw of its rounding?  batch256: the prompt, the first
# 1,024 tokens, read in batches of 256 instead of 384, which rounds another way from there on; fp16: the same with the caches in 16
# bits, beside which batches of 384 do not fit on the card.  Each against llama.cpp's logits with the file as it is (keep/q36.f32,
# e2.sh's); llama.cpp's own probabilities with the engine's weights are in e2/q36--q36q5k-512.tsv already.  About 13 minutes each;
# e2c.py makes the tables.
set -u
W=~/2gbvram; H=$W/i5; E=$W/${BUILD_NAME:-i4r}/build/fourgbvram_logits_dump; NV=248320; D=$H/e2; REF=$H/keep/q36.f32; M=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
cd $D || exit 1; [ -s $REF ] || { echo "no $REF: e2.sh makes it"; exit 1; }
say() { echo "$(date "+%F %T") $*" | tee -a $D/log.txt; }
trap 'rm -rf eng' EXIT
exec 9<>$W/bench.lock
for r in ${RUNS:-batch256 fp16}; do
    case $r in batch256) set -- --prompt-batch 256 ;; fp16) set -- --kv fp16 --prompt-batch 256 ;; *) echo "no run $r"; exit 2 ;; esac
    rm -rf eng; mkdir eng; mkfifo eng/prompt_logits.f32 eng/decode_logits.f32; flock 9; t0=$SECONDS
    cat eng/prompt_logits.f32 eng/decode_logits.f32 | ./klstream kl.ids $NV $REF q36--q36-engine-$r.tsv 2> q36-engine-$r.cmp &
    c=$!; $E $M --dense-type q5_k "$@" --tokens @prompt.ids --decode @decode.ids --out eng --max-context 16640 \
        > q36-engine-$r.out 2> q36-engine-$r.err; rc=$?
    [ $rc = 0 ] || { : > eng/prompt_logits.f32; : > eng/decode_logits.f32; } 2> /dev/null
    wait $c; say "engine q36-engine-$r ($*): exit $rc, compared with $REF: exit $?, $((SECONDS - t0)) s"; flock -u 9
done
python3 $H/e2c.py $D
