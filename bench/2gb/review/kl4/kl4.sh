#!/bin/bash
# kl4.sh - Qwen4 UD-Q4_K_M against llama.cpp, position by position, as i3/kl.sh does with UD-IQ2_XS: the same 4,096 tokens
# of source code, its two spans (past: positions 3,071-4,095, with the indexer; dense: 1,023-2,047), the first part read as
# a prompt and the last 1,024 tokens fed one at a time.  The engine runs the file with --dense-type q5_k, as it must on this
# card, so llama.cpp runs it twice: as it is, and with the same matrices in the same Q5_K (q4parts.py); each in
# micro-batches of 512 and of 64, llama.cpp's own rounding.  llama.cpp's files are made in /dev/shm (24 GB) and removed.
# Output: kl4/<span>/<a>--<b>.tsv (klpos.cpp) and kl4/log.txt; klsum4.py prints the table.  About 20 minutes; it holds
# bench.lock.  Beside this script it needs i3/llrefub.cpp and i3/klpos.cpp compiled as i3/kl.sh does, and convert.so (the
# command is in convert.cpp); rf/build needs its target fourgbvram_logits_dump.
set -u
W=~/2gbvram; H=$W/review/kl4; L=$W/llama.cpp; B=$L/build-sm61/bin; NV=248320; S=/dev/shm/q4parts
E=$W/rf/build/fourgbvram_logits_dump; M=$W/models/Qwen4-35B-A3B-UD-Q4_K_M; LOG=$H/log.txt
say() { echo "$(date "+%F %T") $*" | tee -a $LOG; }
cd $H || exit 1; exec 9<>$W/bench.lock; flock 9
trap 'rm -rf $S' EXIT
say "start, $(free -g | awk '/Mem/ {print $7}') GB of RAM available"
span() { case $1 in past) echo 4096;; dense) echo 2048;; esac; }
for s in dense past; do
    N=$(span $s); R=$((N - 1024)); mkdir -p $s; cd $s
    tr ',' '\n' < $W/i3/p4k.ids | grep -v '^$' | head -$N > all.lst
    head -$R all.lst | paste -sd, > prompt.ids; tail -n +$((R + 1)) all.lst | paste -sd, > decode.ids; tail -n +$R all.lst | paste -sd, > kl.ids
    mkdir -p eng; t0=$SECONDS
    $E $M-00001-of-00002.gguf --tokens @prompt.ids --decode @decode.ids --out eng --max-context 4200 --dense-type q5_k > eng/out 2> eng/err
    say "engine $s: exit $? after $((SECONDS - t0)) s; $(tail -1 eng/err | cut -c1-160)"
    cat eng/prompt_logits.f32 eng/decode_logits.f32 > engine.f32 && rm eng/prompt_logits.f32 eng/decode_logits.f32
    cd ..
done
python3 q4parts.py $M-00001-of-00002.gguf $M-00002-of-00002.gguf $S as-is dense-q5_k 2>&1 | while read -r l; do say "$l"; done
for s in dense past; do for v in as-is dense-q5_k; do for ub in 512 64; do
    t0=$SECONDS
    CUDA_VISIBLE_DEVICES="" ./llrefub $S/$v-00001-of-00003.gguf $s/all.lst $s/$v-$ub.f32 $(($(span $s) - 1025)) $ub 2> $s/$v-$ub.err
    say "llama.cpp $s $v, micro-batches of $ub: exit $? after $((SECONDS - t0)) s; $(tail -1 $s/$v-$ub.err | cut -c1-100)"
done; done; done
rm -rf $S; flock -u 9
for s in dense past; do cd $s
    for p in "as-is-512 as-is-64" "dense-q5_k-512 dense-q5_k-64" "as-is-512 dense-q5_k-512" "dense-q5_k-512 engine" "dense-q5_k-64 engine" "as-is-512 engine" "as-is-64 engine"; do
        set -- $p; ../klpos $1.f32 $2.f32 kl.ids $NV > $1--$2.tsv || say "klpos $p failed"
    done
    cd ..
done
say done
