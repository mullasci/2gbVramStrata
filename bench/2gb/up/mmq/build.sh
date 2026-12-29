#!/bin/bash
# builds mmqspeed.old and mmqspeed.new in the current folder: build.sh PINNED-LLAMA.CPP NEWER-LLAMA.CPP GGML-BASE-LIBRARY
H=$(dirname "$(realpath "$0")"); TY="q8_0 q4_k q5_k q6_k iq2_xs iq2_s iq3_xxs"
cc() { nice -n 19 nvcc -forward-unknown-to-host-compiler -ccbin=/usr/bin/g++-13 -O3 -DNDEBUG -std=c++20 "--generate-code=arch=compute_61,code=[sm_61]" --extended-lambda \
  -use_fast_math "$@"; }
one() { # name root flags
  local n=$1 g=$2/ggml; shift 2; mkdir -p o.$n; local I="-I$g/include -I$g/src -I$g/src/ggml-cuda"
  for t in $TY; do echo "$g/src/ggml-cuda/template-instances/mmq-instance-$t.cu"; done | cat - <(echo "$g/src/ggml-cuda/quantize.cu"; echo "$H/mmqspeed.cu") |
    xargs -P 8 -I{} bash -c 'o=o.'$n'/$(basename {} .cu).o; '"$(declare -f cc)"'; cc '"$I $*"' -c {} -o $o' || return 1
  cc o.$n/*.o "$L" -lpthread -ldl -o mmqspeed.$n
}
L=$3; one old "$1" && one new "$2" -DNEW
