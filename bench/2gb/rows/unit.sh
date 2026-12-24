#!/bin/bash
# unit.sh - cpu_experts_test.cpp on this machine's CPU, with the engine's cpu_experts.cpp before and after: the last line's checksum
# is over the bits of every result, and must be the same
D=~/2gbvram/rows; mkdir -p $D/unit; cd $D/unit || exit 1
for b in before after; do s=$D/src; [ $b = before ] && s=~/2gbvram/i4r/src
    mkdir -p $b; cp $s/src/fourgbvram/{cpu_experts.cpp,cpu_experts.hpp,spin.hpp} $D/src/src/fourgbvram/cpu_experts_test.cpp $b/
    g++-13 -O3 -std=c++20 -mavx2 -mfma -mf16c -I $D/src/include $b/cpu_experts_test.cpp $b/cpu_experts.cpp $D/build/libstrata_quant.a -lpthread -o $b/test 2> $b/err.txt || { head -5 $b/err.txt; exit 1; }
    echo "$b: $($b/test | tail -1)"
done
