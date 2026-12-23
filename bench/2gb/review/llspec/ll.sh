#!/bin/bash
# ll.sh TAG MODEL PROMPT.txt ARGS... - one run of llama.cpp's speculative-simple on the card, the experts on the CPU: its
# answer, the rate, the guesses taken and the peak VRAM.  llama.cpp's build here has no such program; it was compiled
# against that build's libraries, in llama.cpp's folder with B=build-sm61/bin:
#   g++ -O2 -std=c++17 -I include -I common -I ggml/include -I vendor -I src examples/speculative-simple/speculative-simple.cpp \
#     -o ~/2gbvram/review/llspec/speculative-simple -L $B -lllama-common -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,$PWD/$B -lpthread
W=~/2gbvram; D=$W/review/llspec; L=$W/llama.cpp/build-sm61/bin
tag=$1; model=$2; prompt=$3; shift 3
exec 9<>$W/bench.lock; flock -w 45 9 || { echo "LOCK BUSY"; exit 9; }
base=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 > $D/$tag.vram & mon=$!
LD_LIBRARY_PATH=$L timeout 100 $D/speculative-simple -m $W/models/$model -ngl 99 -ot exps=CPU -ub 128 -fa on -t 10 -c 4096 --temp 0 -n 128 --seed 1 -f $prompt "$@" > $D/$tag.out 2> $D/$tag.err < /dev/null
rc=$?; kill $mon; wait $mon 2>/dev/null
echo "$tag rc $rc base $base peak $(sort -n $D/$tag.vram | tail -1) MiB"
grep -h -i -E "encoded|decoded|n_draft|n_drafted|n_accept|accept|out of memory|failed|error|eval time" $D/$tag.err $D/$tag.out | cut -c1-200 | tail -14
