#!/bin/bash
# buildtime.sh LLAMA.CPP SOURCE - what ninja, ccache and mold are worth on this machine: the README's build of strata-fourgbvram, 10 jobs, 3 rounds of
#   plain         CMake's defaults (make, GNU ld), no cache (ccache off: llama.cpp's CMake files would turn it on by themselves)
#   tools-first   ninja, mold, and ccache with nothing in it
#   tools-again   the same from an empty build folder, ccache filled by the build before
#   plain-edit, tools-edit   one line more in src/fourgbvram/engine.cpp, built on
# SOURCE is copied, the compiler cache is one of its own.  Holds bench.lock.  Prints a line a build; CSV in buildtime.csv
set -u
W=~/2gbvram; H=$W/readme; T=$H/time; L=$1; mkdir -p $T; exec 9<>$W/bench.lock; flock 9
rsync -a --delete --exclude .git --exclude 'build*' --exclude .venv "$2/" $T/src/; cp $T/src/src/fourgbvram/engine.cpp $T/engine.cpp
export CCACHE_DIR=$T/ccache; unset CMAKE_GENERATOR; cd $T || exit 1
A="-DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=61-real -DSTRATA_MMQ_KQUANTS=ON
   -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_FOURGBVRAM_MMQ=ON -DSTRATA_GGML_DIR=$L -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13"
TOOLS="-G Ninja -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DCMAKE_LINKER_TYPE=MOLD"
conf() { cmake -S src -B $1 $A ${2:-} > $1.conf.txt 2>&1 || { echo "configure $1 failed"; exit 1; }; }
build() { local t0 t1; [ $2 = b-plain ] && export CCACHE_DISABLE=1 || unset CCACHE_DISABLE; t0=$(date +%s.%N); cmake --build $2 --target strata-fourgbvram -j 10 > $2.build.txt 2>&1; local rc=$?; t1=$(date +%s.%N)
    echo "$1,$r,$rc,$(python3 -c "print('%.1f' % ($t1 - $t0))")" | tee -a buildtime.csv; }
for r in 1 2 3; do
    cp engine.cpp src/src/fourgbvram/engine.cpp; rm -rf $T/b-plain $T/b-tools $T/ccache
    conf b-plain -DGGML_CCACHE=OFF; build plain b-plain; conf b-tools "$TOOLS"; build tools-first b-tools
    rm -rf $T/b-tools; conf b-tools "$TOOLS"; build tools-again b-tools
    echo "namespace { [[maybe_unused]] const int build_probe_$r = $r; }" >> src/src/fourgbvram/engine.cpp; build plain-edit b-plain; build tools-edit b-tools
done
echo "buildtime.sh done $(date +%T)"
