#!/bin/bash
# tbo.sh - llama.cpp test-backend-ops perf, MUL_MAT one column, the dense shapes of Qwen3.6 on the GTX 1050.
exec 9>~/2gbvram/bench.lock; flock 9
T=~/2gbvram/llama.cpp/build-sm61/bin/test-backend-ops
$T perf -o MUL_MAT -b CUDA0 2>&1 | grep -E "type_a=(q5_K|q6_K|q4_K|f32|f16),.*n=1," | head -60
