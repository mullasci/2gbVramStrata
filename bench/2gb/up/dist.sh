#!/bin/bash
# How far the engine is from llama.cpp once U3 to U5 are decided: E2 again (i5/e2.sh: 16,384 tokens of code, positions 1,023 to 16,383),
# with the engine as decided.  One run a pass: a pass gives the same bits every time.   dist.sh BUILD LBUILD     PARTS chooses
#   BUILD   a folder with fourgbvram_logits_dump, the decided engine
#   LBUILD  the same from a tree with ll/stages.patch.py on it, for b
#   q36   Qwen3.6, 1,024 tokens as a prompt and the rest one by one, against llama.cpp's kept logits (the file as it is) and the exact reading's   15 min
#   q36w  the same against llama.cpp with the engine's Q5_K weights, as E2's 0.1255: its logits made again (15 GB, removed at the end)   27 min
#   q4    Qwen4 UD-IQ2_XS: llama.cpp's logits made again (15 GB on the big disk, removed at the end), then the engine the same way   45 min
#   b     Qwen3.6, the whole text in batches, as sums.sh's part exact: the pass that sees the CPU's share   36 min
# To set beside them: 24 December (i5/e2/*.tsv, before the new sums) and 28 December (sums/ll/*.tsv, share 0.65).  Log dist/dist.txt.
set -u
W=~/2gbvram; D=$W/up/dist; E=$1/fourgbvram_logits_dump; L=$2/fourgbvram_logits_dump; BIG=/mnt/AI-models/2gbvram; NV=248320
Q36=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf; Q4=$W/models/Qwen4-35B-A3B-UD-IQ2_XS; mkdir -p $D/b && cd $D || exit 1
say() { echo "$(date "+%F %T") $*" | tee -a dist.txt; }
cp $W/i5/e2/{prompt,decode,kl}.ids $W/i5/e2/all.lst $W/ll/out/all.ids . ; KS=$W/ll/klstream; exec 9<>$W/bench.lock
engine() { local n=$1 a=$2 rc c t0; shift 2; rm -rf eng; mkdir eng; mkfifo eng/prompt_logits.f32 eng/decode_logits.f32; flock 9; t0=$SECONDS
    cat eng/prompt_logits.f32 eng/decode_logits.f32 | $KS kl.ids $NV "$@" 2> $n.cmp & c=$!
    $E $a --tokens @prompt.ids --decode @decode.ids --out eng --max-context 16640 > $n.out 2> $n.err; rc=$?
    [ $rc = 0 ] || { : > eng/prompt_logits.f32; : > eng/decode_logits.f32; } 2> /dev/null
    wait $c; say "$n: exit $rc, compared: $?, $((SECONDS - t0)) s"; rm -rf eng; flock -u 9; }
for p in ${PARTS:-q36 q36w q4 b}; do case $p in
q36) engine q36 "$Q36 --dense-type q5_k" $W/i5/keep/q36.f32 q36--now.tsv $BIG/ll/x.f32 x--now.tsv ;;
q36w) [ "$(df -BG --output=avail $BIG | tail -n 1 | tr -dc 0-9)" -gt 40 ] || { say "the big disk is too full"; exit 1; }
     flock 9; t0=$SECONDS; CUDA_VISIBLE_DEVICES="" $W/review/kl4/llrefub /dev/shm/ll-q36q5k.gguf all.lst $BIG/dist-q5k.f32 1023 512 2> q5k-512.err; rc=$?; say "llama.cpp q36q5k: exit $rc, $((SECONDS - t0)) s"; flock -u 9
     [ $rc = 0 ] && engine q36w "$Q36 --dense-type q5_k" $BIG/dist-q5k.f32 q36q5k--now.tsv $W/i5/keep/q36.f32 q36--again.tsv && { cmp q36--again.tsv q36--now.tsv && say "q36w: the same lines as q36"; }; rm -f $BIG/dist-q5k.f32 ;;
q4)  [ "$(df -BG --output=avail $BIG | tail -n 1 | tr -dc 0-9)" -gt 40 ] || { say "the big disk is too full"; exit 1; }
     flock 9; t0=$SECONDS; CUDA_VISIBLE_DEVICES="" $W/review/kl4/llrefub $Q4-llama.gguf all.lst $BIG/dist-iq2.f32 1023 512 2> iq2-512.err; rc=$?; say "llama.cpp iq2: exit $rc, $((SECONDS - t0)) s"; flock -u 9
     [ $rc = 0 ] && engine q4 $Q4-00001-of-00002.gguf $BIG/dist-iq2.f32 iq2--now.tsv; rm -f $BIG/dist-iq2.f32 ;;
b)   S=$BIG/dist-b.bin; Q=/dev/shm/ll-q36q5k.gguf; flock 9; t0=$SECONDS
     STRATA_STAGES=$S $L $Q36 --dense-type q5_k --no-graphs --tokens @all.ids --out b --max-context 16640 > b.out 2> b.err; say "b: exit $?, $((SECONDS - t0)) s"
     rm -f pipe; mkfifo pipe; t0=$SECONDS; $KS kl.ids $NV $W/i5/keep/q36.f32 q36--bx.tsv $BIG/ll/x.f32 x--bx.tsv < pipe 2> bx.cmp & c=$!
     CUDA_VISIBLE_DEVICES="" $W/ll/llayers $Q all.lst --from 1023 --logits pipe --exact --states $S --stats statsb 2> bx.err; rc=$?; [ $rc = 0 ] || : > pipe
     wait $c; say "bx: exit $rc, compared: $?, $((SECONDS - t0)) s"; rm -f pipe $S; flock -u 9 ;;
esac; done; say done
