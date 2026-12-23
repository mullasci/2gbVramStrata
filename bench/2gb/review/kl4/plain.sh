#!/bin/bash
# plain.sh 2bit|4bit - Qwen4 against llama.cpp, position by position, on plain source code: M5's long text without its chat
# wrapper (n32000.ids from its fourth token on), 4,096 tokens.  One run a side: the engine reads 1,024 tokens as a prompt and
# is fed the other 3,072 one at a time, llama.cpp reads all of them on the CPU in micro-batches of 512 and of 64, and
# positions 1,023-4,095 are compared (from 2,051 on with the indexer).  2bit: UD-IQ2_XS as it is.  4bit: UD-Q4_K_M with
# --dense-type q5_k, and llama.cpp with the same weights (q4parts.py, in /dev/shm).  The engine and llama.cpp run side by side.
# Output: kl4/plain-<file>/<a>--<b>.tsv and kl4/plain.log; plainsum.py prints the table.  It needs what kl4.sh needs, and for
# 2bit llama.cpp's own copy of the file (bench/q4split.py).
set -u
W=~/2gbvram; H=$W/review/kl4; NV=248320; S=/dev/shm/q4parts; F=${1:?2bit or 4bit}; D=$H/plain-$F; mkdir -p $D/eng; cd $D
say() { echo "$(date "+%F %T") $F: $*" | tee -a $H/plain.log; }
exec 9<>$W/bench.lock; flock 9; trap 'rm -rf $S' EXIT
tr ',' '\n' < $W/m5/long/n32000.ids | grep -v '^$' | tail -n +4 | head -4096 > all.lst
head -1024 all.lst | paste -sd, > prompt.ids; tail -n +1025 all.lst | paste -sd, > decode.ids; tail -n +1024 all.lst | paste -sd, > kl.ids
M=$W/models/Qwen4-35B-A3B
if [ $F = 2bit ]; then E=$M-UD-IQ2_XS-00001-of-00002.gguf; A=; R=$M-UD-IQ2_XS-llama.gguf
else E=$M-UD-Q4_K_M-00001-of-00002.gguf; A="--dense-type q5_k"; R=$S/dense-q5_k-00001-of-00003.gguf
     (cd $H && python3 q4parts.py $M-UD-Q4_K_M-00001-of-00002.gguf $M-UD-Q4_K_M-00002-of-00002.gguf $S dense-q5_k > $D/parts.txt 2>&1) || { say "parts failed"; exit 1; }; say "$(tail -1 parts.txt)"; fi
t0=$SECONDS
( $W/rf/build/fourgbvram_logits_dump $E --tokens @prompt.ids --decode @decode.ids --out eng --max-context 4200 $A > eng/out 2> eng/err; say "engine: exit $? after $((SECONDS - t0)) s"
  cat eng/prompt_logits.f32 eng/decode_logits.f32 > engine.f32 && rm eng/*.f32 ) &
for ub in 512 64; do CUDA_VISIBLE_DEVICES="" ../llrefub $R all.lst ll$ub.f32 1023 $ub 2> ll$ub.err; say "llama.cpp $ub: exit $? after $((SECONDS - t0)) s"; done
wait; rm -rf $S; flock -u 9
for p in "ll512 ll64" "ll512 engine" "ll64 engine"; do set -- $p; ../klpos $1.f32 $2.f32 kl.ids $NV > $1--$2.tsv & done; wait
rm -f *.f32; say "done"
