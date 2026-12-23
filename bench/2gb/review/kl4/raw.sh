#!/bin/bash
# raw.sh - is it the chat wrapper?  llama.cpp against itself (micro-batches of 512 and 64) on the first 2,048 tokens of the
# same text without its first three tokens, "<|im_start|>user\n"; Qwen4 UD-IQ2_XS.  Rows 1,023-2,047, as kl.sh's "dense".
W=~/2gbvram; cd $W/review/kl4; mkdir -p raw2; cd raw2
exec 9<>$W/bench.lock; flock 9
tr ',' '\n' < $W/m5/long/n32000.ids | grep -v '^$' | tail -n +4 | head -2048 > all.lst; tail -n +1024 all.lst | paste -sd, > kl.ids
for ub in 512 64; do t0=$SECONDS
  CUDA_VISIBLE_DEVICES="" ../llrefub $W/models/Qwen4-35B-A3B-UD-IQ2_XS-llama.gguf all.lst ref$ub.f32 1023 $ub 2> ref$ub.err; echo "ub $ub exit $? $((SECONDS - t0)) s"
done
flock -u 9; ../klpos ref512.f32 ref64.f32 kl.ids 248320 > ref512-ref64.tsv; rm -f *.f32; echo "raw done $(date +%T)"
