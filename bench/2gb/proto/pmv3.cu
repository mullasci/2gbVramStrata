// pmv3.cu - the library's pascal_mmvq.cuh, built alone: Q6_K 4096 x 2048 one column, its registers and its time.
//   nvcc -O3 -std=c++20 --use_fast_math -arch=sm_61 -I. -o pmv3 pmv3.cu
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <cstring>

constexpr int WARP = 32;
struct Q81Block { half2 ds; int8_t qs[32]; };
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, WARP);
    return x;
}
#define STRATA_DP4A(a, b, c) __dp4a((a), (b), (c))
#include "pascal_mmvq.cuh"

int main(int argc, char** argv) {
    const int type = argc > 1 ? atoi(argv[1]) : 14, n_in = argc > 2 ? atoi(argv[2]) : 4096, n_out = argc > 3 ? atoi(argv[3]) : 2048;
    const int nc = argc > 4 ? atoi(argv[4]) : 1;
    const int bs = type == 13 ? 176 : type == 12 ? 144 : 210;
    const size_t wbytes = size_t(n_in / 256) * bs * n_out;
    const int copies = (int) std::max<size_t>(1, std::min<size_t>(16, (size_t(96) << 20) / wbytes));
    std::vector<uint8_t> w(wbytes);
    std::mt19937 g(3);
    for (auto& b : w) b = (uint8_t) g();
    for (size_t k = 0; k < wbytes / bs; ++k) { uint16_t h = 0x1400 | (g() & 0x3ff); memcpy(&w[k * bs + (type == 14 ? 208 : 0)], &h, 2); }
    std::vector<uint8_t*> dw(copies);
    for (auto& p : dw) { cudaMalloc(&p, wbytes); cudaMemcpy(p, w.data(), wbytes, cudaMemcpyHostToDevice); }
    std::vector<Q81Block> x(size_t(nc) * n_in / 32);
    for (auto& b : x) { b.ds = __halves2half2(__float2half(0.01f), __float2half(0.f)); for (auto& q : b.qs) q = (int8_t) (g() % 200 - 100); }
    Q81Block* dx; float* dy;
    cudaMalloc(&dx, x.size() * sizeof(Q81Block)); cudaMemcpy(dx, x.data(), x.size() * sizeof(Q81Block), cudaMemcpyHostToDevice);
    cudaMalloc(&dy, size_t(nc) * n_out * 4);
    cudaStream_t s; cudaStreamCreate(&s);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int i = 0; i < 5; ++i) pmv::run(type, dw[i % copies], dx, dy, n_in, n_out, nc, s);
    cudaEventRecord(e0, s);
    for (int i = 0; i < 200; ++i) pmv::run(type, dw[i % copies], dx, dy, n_in, n_out, nc, s);
    cudaEventRecord(e1, s); cudaEventSynchronize(e1);
    float ms; cudaEventElapsedTime(&ms, e0, e1);
    printf("type %d %dx%d T=%d: %.1f us, %.1f GB/s (%s)\n", type, n_in, n_out, nc, 1000.0 * ms / 200, wbytes / (1e6 * ms / 200),
           cudaGetErrorString(cudaGetLastError()));
    return 0;
}
