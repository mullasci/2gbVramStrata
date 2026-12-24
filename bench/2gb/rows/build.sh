#!/bin/bash
# build.sh - the engine with the copied rows (src: this repository at the commit measured), an MMQ build configured as item 4's
cd ~/2gbvram/rows || exit 1
echo "configure $(date +%T)"
nice -n 19 cmake -S src -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61-real -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_FOURGBVRAM_MMQ=ON \
  -DSTRATA_GGML_DIR=$HOME/2gbvram/llama.cpp -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 -DCMAKE_C_COMPILER=/usr/bin/gcc-13 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_C_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DCMAKE_LINKER_TYPE=MOLD -DSTRATA_PLE_FIXTURE_DIR=$HOME/2gbvram/rows/src/bench/micro > configure.log 2>&1 || { echo "configure failed"; exit 1; }
echo "build $(date +%T)"
nice -n 19 cmake --build build --target strata-fourgbvram -j 10 > build.log 2>&1 && echo "built $(date +%T)" || { echo "build failed $(date +%T)"; grep -m5 error build.log; exit 1; }
