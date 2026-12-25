#!/bin/bash
# lllen.sh - copylen.py's question to llama.cpp (llprobe.cpp), on the CPU, its attention caches in 16 bits: how likely is every token of four right copies at the
# four shortest lengths, 34,000 to 51,000 tokens?  Qwen3.6 UD-Q4_K_M as the file is, and with the dense weights in Q5_K as the engine has them on this card
# (i5/densefile.py; 21 GB in /dev/shm meanwhile).  About 70 minutes each.  Output ll-file.tsv and ll-q5k.tsv, copylen.py take's tables in ll.md, log ll.txt.
W=~/2gbvram; H=$W/copy; T=${TREE:-$H/src}; L=$W/llama.cpp; B=$L/build-sm61/bin; M=$W/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf; S=/dev/shm/q36q5k.gguf
cd $H || exit 1; export PYTHONPATH=$W/pylib CUDA_VISIBLE_DEVICES=""; trap 'rm -f $S' EXIT
g++ -O2 -std=c++17 -I $L/include -I $L/ggml/include $T/bench/2gb/copy/llprobe.cpp -o llprobe -L $B -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,$B || exit 1
(cd $T && python3 bench/2gb/copy/copylen.py plan q36 $H/plan.txt --after ${AFTER:-0,1,2,4}) || exit 1
exec 9<>$W/bench.lock
for v in ${VARIANTS:-file q5k}; do
    flock 9; m=$M; if [ $v = q5k ]; then m=$S; python3 $W/i5/densefile.py $M $S 2>&1 | tail -1 || exit 1; fi
    echo "$(date "+%F %T") $v"; ./llprobe $m plan.txt ${CTX:-60000} > ll-$v.tsv 2> ll-$v.err; echo "$v: exit $?, $(wc -l < ll-$v.tsv) tokens"; grep -E "^[0-9]+ tokens read|^  " ll-$v.err; rm -f $S; flock -u 9
done
cd $T; for v in ${VARIANTS:-file q5k}; do echo "llama.cpp, $v"; python3 bench/2gb/copy/copylen.py take q36 $H/ll-$v.tsv llama-$v --record; done > $H/ll.md; cat $H/ll.md
echo "ll done $(date "+%F %T")"
