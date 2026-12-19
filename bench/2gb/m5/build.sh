#!/bin/bash
cd ~/2gbvram/m5
echo "configure $(date)"
nice -n 19 cmake -S src -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61-real -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_FOURGBVRAM_MMQ=ON \
  -DSTRATA_GGML_DIR=$HOME/2gbvram/llama.cpp -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 -DCMAKE_C_COMPILER=/usr/bin/gcc-13 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_C_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DCMAKE_LINKER_TYPE=MOLD -DSTRATA_PLE_FIXTURE_DIR=$HOME/2gbvram/m5/src/bench/micro > configure.log 2>&1 || { echo configure failed; exit 1; }
echo "build $(date)"
nice -n 19 cmake --build build --target strata-fourgbvram -j 6 > build.log 2>&1 && echo "built $(date)" || echo "build failed $(date)"
