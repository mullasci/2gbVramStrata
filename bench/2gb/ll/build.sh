#!/bin/bash
# build.sh - in ~/2gbvram/ll: the engine's logits dump with the recorder (src: this repository at the commit measured, patched), configured
# as ck/build.sh's, and llama.cpp's side; holds bench.lock
W=~/2gbvram; cd $W/ll || exit 1; exec 9<>$W/bench.lock; flock 9; LL=$W/llama.cpp
g++ -O3 -march=native -std=c++17 -pthread llayers.cpp -I $LL/include -I $LL/ggml/include -L $LL/build-sm61/bin -lllama -lggml -lggml-base -lggml-cpu \
    -Wl,-rpath,$LL/build-sm61/bin -o llayers || exit 1
g++ -O3 -march=native -std=c++17 -pthread $W/i5/klstream.cpp -o klstream || exit 1
grep -q STRATA_STAGES src/src/fourgbvram/qwen35.cpp || python3 stages.patch.py src || exit 1
nice -n 19 cmake -S src -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61-real -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_FOURGBVRAM_MMQ=ON \
  -DSTRATA_GGML_DIR=$W/llama.cpp -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 -DCMAKE_C_COMPILER=/usr/bin/gcc-13 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_C_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DCMAKE_LINKER_TYPE=MOLD > configure.log 2>&1 || { echo "configure failed"; exit 1; }
nice -n 19 cmake --build build --target fourgbvram_logits_dump -j 10 > build.log 2>&1 && echo "built $(date +%T)" || { grep -m5 error build.log; exit 1; }
