#!/bin/bash
# builds the engine of SRC in BUILD, as sums.sh does (ccache keeps what is the same): build.sh SRC BUILD LLAMA.CPP [TARGET ...]
# EXTRA: more options for cmake.  Holds the card's lock.
S=$(realpath "$1") B=$2 L=$(realpath "$3"); shift 3; export CCACHE_BASEDIR=$HOME/2gbvram CCACHE_NOHASHDIR=1
exec 9<> ~/2gbvram/bench.lock; flock 9
nice -n 19 cmake -G Ninja -S "$S" -B "$B" -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=61-real \
  -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_FOURGBVRAM_MMQ=ON -DSTRATA_GGML_DIR="$L" -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-13 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_C_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DCMAKE_LINKER_TYPE=MOLD -DSTRATA_BUILD_TESTS=ON $EXTRA && nice -n 19 cmake --build "$B" -j 18 --target strata-fourgbvram "$@"
