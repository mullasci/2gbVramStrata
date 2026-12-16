// src/kernels/pascal_mmvq_parity.cpp - the Pascal decode products (native_mmvq_set_pascal, pascal_mmvq.cuh) against the
// exact kernels, on synthetic Q4_K, Q5_K and Q6_K matrices of 2048 and 4096 inputs (GPU, no model):
//   * every output within float rounding of the exact kernels' (the integer dots are the same; the float sums go in
//     another order): |pascal - exact| <= 2e-5 of the column's largest |exact|;
//   * every column of a 2-8 column call bitwise the one-column call on that column, the engine's rule that a window's
//     tokens come out as each would alone;
//   * native_mmvq_il() bitwise native_mmvq() with them on (both entry points take them);
//   * rows past a multiple of the grid (an odd count) and narrow matrices (512 rows).
// Forced on whatever the card (mode 2); on a card without dp4a STRATA_DP4A emulates it.  --bench times both kernels
// on Qwen3.6-35B-A3B's decode shapes instead.
//
//     build/pascal_mmvq_parity [--bench]
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::kernels;

namespace {

struct Case {
    const char* name;
    int type, n_in, n_out, block_bytes;
    int scale_at[2];   // byte offsets of a block's fp16 scales, -1: none
};
const Case CASES[] = {
    {"Q5_K 2048x8192", 13, 2048, 8192, 176, {0, 2}},     {"Q5_K 2048x512", 13, 2048, 512, 176, {0, 2}},
    {"Q5_K 2048x2051 odd", 13, 2048, 2051, 176, {0, 2}}, {"Q5_K 4096x2048", 13, 4096, 2048, 176, {0, 2}},
    {"Q4_K 2048x4096", 12, 2048, 4096, 144, {0, 2}},     {"Q4_K 2048x2051 odd", 12, 2048, 2051, 144, {0, 2}},
    {"Q4_K 4096x1024", 12, 4096, 1024, 144, {0, 2}},     {"Q6_K 4096x2048", 14, 4096, 2048, 210, {208, -1}},
    {"Q6_K 2048x512", 14, 2048, 512, 210, {208, -1}},    {"Q6_K 2048x2051 odd", 14, 2048, 2051, 210, {208, -1}},
    {"Q6_K 4096x1030 odd", 14, 4096, 1030, 210, {208, -1}},
};

uint16_t sane_half(std::mt19937& rng) {   // a normal fp16 of either sign, 2^-10 .. 2^-6
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}
bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

int run_case(const Case& c, cudaStream_t s) {
    const std::size_t wbytes = native_mmvq_weight_bytes(c.type, c.n_in, c.n_out);
    std::mt19937 rng(2024u + (unsigned) c.type * 17u + (unsigned) c.n_out);
    std::vector<uint8_t> w(wbytes);
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    const std::size_t n_blocks = (std::size_t) c.n_out * (std::size_t) (c.n_in / 256);
    if (n_blocks * (std::size_t) c.block_bytes != wbytes) {
        std::printf("FAIL %s: weight bytes\n", c.name);
        return 1;
    }
    for (std::size_t k = 0; k < n_blocks; ++k)
        for (int at : c.scale_at)
            if (at >= 0) {
                const uint16_t h = sane_half(rng);
                std::memcpy(&w[k * (std::size_t) c.block_bytes + (std::size_t) at], &h, 2);
            }
    void* dw = nullptr;
    if (!ck(cudaMalloc(&dw, wbytes), "malloc w") || !ck(cudaMemcpy(dw, w.data(), wbytes, cudaMemcpyHostToDevice), "copy w"))
        return 1;
    int bad = 0;
    constexpr int T_MAX = 8;
    std::vector<float> x((std::size_t) T_MAX * c.n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    float *dx = nullptr, *yref = nullptr, *yp = nullptr, *y1 = nullptr;
    void *xq = nullptr, *xil = nullptr;
    const std::size_t ybytes = (std::size_t) T_MAX * c.n_out * 4;
    if (!ck(cudaMalloc(&dx, x.size() * 4), "malloc x") || !ck(cudaMalloc(&xq, native_q8_1_bytes(c.n_in, T_MAX)), "malloc xq") ||
        !ck(cudaMalloc(&xil, native_q8_1_il_bytes(c.n_in, T_MAX)), "malloc xil") ||
        !ck(cudaMalloc((void**) &yref, ybytes), "malloc yref") || !ck(cudaMalloc((void**) &yp, ybytes), "malloc yp") ||
        !ck(cudaMalloc((void**) &y1, ybytes), "malloc y1"))
        return 1;
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");
    native_quantize_q8_1(dx, xq, c.n_in, T_MAX, s);
    const std::size_t col_q8 = native_q8_1_bytes(c.n_in, 1);
    std::vector<float> a((std::size_t) T_MAX * c.n_out), b(a.size()), one(a.size());
    double worst = 0;
    for (int T = 1; T <= T_MAX; ++T) {
        native_mmvq_set_pascal(0);
        native_mmvq(c.type, dw, xq, yref, c.n_in, c.n_out, T, s);
        native_mmvq_set_pascal(2);
        ck(cudaMemset(yp, 0xff, ybytes), "memset");
        native_mmvq(c.type, dw, xq, yp, c.n_in, c.n_out, T, s);
        // one column at a time: the bits a token alone gets
        ck(cudaMemset(y1, 0xff, ybytes), "memset");
        for (int j = 0; j < T; ++j)
            native_mmvq(c.type, dw, static_cast<const uint8_t*>(xq) + (std::size_t) j * col_q8, y1 + (std::size_t) j * c.n_out,
                        c.n_in, c.n_out, 1, s);
        if (!ck(cudaStreamSynchronize(s), "run")) return 1;
        const std::size_t n = (std::size_t) T * c.n_out;
        ck(cudaMemcpy(a.data(), yref, n * 4, cudaMemcpyDeviceToHost), "read ref");
        ck(cudaMemcpy(b.data(), yp, n * 4, cudaMemcpyDeviceToHost), "read pascal");
        ck(cudaMemcpy(one.data(), y1, n * 4, cudaMemcpyDeviceToHost), "read one");
        long long far = 0, unlike = 0, nonfinite = 0;
        for (int j = 0; j < T; ++j) {
            double big = 0;
            for (int r = 0; r < c.n_out; ++r) big = std::max(big, (double) std::fabs(a[(std::size_t) j * c.n_out + r]));
            for (int r = 0; r < c.n_out; ++r) {
                const std::size_t i = (std::size_t) j * c.n_out + r;
                if (!std::isfinite(b[i]) || !std::isfinite(a[i])) ++nonfinite;
                const double e = std::fabs((double) b[i] - (double) a[i]) / (big > 0 ? big : 1.0);
                worst = std::max(worst, e);
                if (e > 2e-5) ++far;
                if (std::memcmp(&b[i], &one[i], 4) != 0) ++unlike;
            }
        }
        if (far || unlike || nonfinite) {
            ++bad;
            std::printf("FAIL %-20s T=%d: %lld outputs past 2e-5 of the exact kernels', %lld columns' bits unlike their "
                        "one-column call, %lld non-finite (of %zu)\n", c.name, T, far, unlike, nonfinite, n);
        }
        // the interleaved entry point takes them too (from the plain blocks; the interleaved copy is not read)
        if (T >= 2) native_q8_1_interleave(xq, xil, c.n_in, T, s);
        ck(cudaMemset(y1, 0xff, ybytes), "memset");
        native_mmvq_il(c.type, dw, xq, T >= 2 ? xil : xq, y1, c.n_in, c.n_out, T, s);
        if (!ck(cudaStreamSynchronize(s), "il")) return 1;
        ck(cudaMemcpy(one.data(), y1, n * 4, cudaMemcpyDeviceToHost), "read il");
        if (std::memcmp(one.data(), b.data(), n * 4) != 0) {
            ++bad;
            std::printf("FAIL %-20s T=%d: native_mmvq_il's bits unlike native_mmvq's\n", c.name, T);
        }
    }
    native_mmvq_set_pascal(0);
    std::printf("%s %-20s worst |pascal - exact| %.2e of the column's largest\n", bad ? "FAIL" : "ok  ", c.name, worst);
    cudaFree(dx); cudaFree(xq); cudaFree(xil); cudaFree(yref); cudaFree(yp); cudaFree(y1); cudaFree(dw);
    return bad;
}

// --bench: the exact kernels and the Pascal ones on Qwen3.6-35B-A3B's decode shapes, each call on another copy of the
// weights (96 MB of copies, past the L2 cache, as a layer's call finds them), the mean of 200 calls after 5.
struct BenchCase {
    const char* name;
    int type, n_in, n_out, ncols;
};
const BenchCase BENCH[] = {
    {"Q5_K attn_qkv 2048x8192", 13, 2048, 8192, 1}, {"Q5_K attn_gate 2048x4096", 13, 2048, 4096, 1},
    {"Q5_K shexp 2048x512", 13, 2048, 512, 1},       {"Q5_K attn_output 4096x2048", 13, 4096, 2048, 1},
    {"Q6_K ssm_out 4096x2048", 14, 4096, 2048, 1},   {"Q6_K attn_k 2048x512", 14, 2048, 512, 1},
    {"Q6_K attn_q 2048x8192", 14, 2048, 8192, 1},    {"Q4_K draft head 2048x131072", 12, 2048, 131072, 1},
    {"Q4_K head 2048x248320", 12, 2048, 248320, 1},  {"Q4_K head 2048x248320", 12, 2048, 248320, 2},
    {"Q5_K attn_qkv 2048x8192", 13, 2048, 8192, 2},  {"Q6_K ssm_out 4096x2048", 14, 4096, 2048, 2},
};
int bench(cudaStream_t s) {
    for (const BenchCase& c : BENCH) {
        const std::size_t wbytes = native_mmvq_weight_bytes(c.type, c.n_in, c.n_out);
        const int copies = (int) std::max<std::size_t>(1, std::min<std::size_t>(16, (std::size_t(96) << 20) / wbytes));
        std::vector<uint8_t> w(wbytes);
        std::mt19937 rng(5u);
        for (auto& b : w) b = (uint8_t) (rng() & 0xff);
        const int bs = c.type == 13 ? 176 : c.type == 12 ? 144 : 210, at = c.type == 14 ? 208 : 0;
        for (std::size_t k = 0; k < wbytes / (std::size_t) bs; ++k) {
            const uint16_t h1 = sane_half(rng), h2 = sane_half(rng);
            std::memcpy(&w[k * bs + at], &h1, 2);
            if (c.type != 14) std::memcpy(&w[k * bs + 2], &h2, 2);
        }
        std::vector<void*> dw(copies, nullptr);
        for (auto& p : dw)
            if (!ck(cudaMalloc(&p, wbytes), "malloc w") || !ck(cudaMemcpy(p, w.data(), wbytes, cudaMemcpyHostToDevice), "copy w"))
                return 1;
        std::vector<float> x((std::size_t) c.ncols * c.n_in);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : x) v = nd(rng);
        float *dx = nullptr, *y = nullptr;
        void* xq = nullptr;
        if (!ck(cudaMalloc(&dx, x.size() * 4), "malloc x") || !ck(cudaMalloc(&xq, native_q8_1_bytes(c.n_in, c.ncols)), "malloc xq") ||
            !ck(cudaMalloc((void**) &y, (std::size_t) c.ncols * c.n_out * 4), "malloc y"))
            return 1;
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");
        native_quantize_q8_1(dx, xq, c.n_in, c.ncols, s);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        double us[2] = {0, 0};
        for (int mode : {0, 2}) {
            native_mmvq_set_pascal(mode);
            for (int i = 0; i < 5; ++i) native_mmvq(c.type, dw[i % copies], xq, y, c.n_in, c.n_out, c.ncols, s);
            cudaEventRecord(e0, s);
            for (int i = 0; i < 200; ++i) native_mmvq(c.type, dw[i % copies], xq, y, c.n_in, c.n_out, c.ncols, s);
            cudaEventRecord(e1, s);
            if (!ck(cudaEventSynchronize(e1), "bench")) return 1;
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            us[mode ? 1 : 0] = 1000.0 * ms / 200;
        }
        native_mmvq_set_pascal(0);
        std::printf("BENCH %-28s T=%d  exact %8.1f us %5.1f GB/s | pascal %8.1f us %5.1f GB/s | %.2fx\n", c.name, c.ncols,
                    us[0], wbytes / (us[0] * 1e3), us[1], wbytes / (us[1] * 1e3), us[0] / us[1]);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(dx); cudaFree(xq); cudaFree(y);
        for (void* p : dw) cudaFree(p);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    int dev = 0;
    cudaDeviceProp prop{};
    if (!ck(cudaGetDevice(&dev), "device") || !ck(cudaGetDeviceProperties(&prop, dev), "properties")) return 1;
    std::printf("pascal_mmvq_parity on %s (compute capability %d.%d)\n", prop.name, prop.major, prop.minor);
    cudaStream_t s = nullptr;
    if (!ck(cudaStreamCreate(&s), "stream")) return 1;
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) return bench(s);
    int bad = 0;
    for (const Case& c : CASES) bad += run_case(c, s);
    // off by default, and mode 1 only on a 6.1 card: a call there with mode 1 is the exact kernels' elsewhere
    native_mmvq_set_pascal(0);
    if (native_mmvq_pascal() != 0) {
        ++bad;
        std::printf("FAIL native_mmvq_set_pascal(0) left it on\n");
    }
    cudaStreamDestroy(s);
    std::printf(bad ? "pascal_mmvq_parity: %d FAILED\n" : "pascal_mmvq_parity: all passed\n", bad);
    return bad ? 1 : 0;
}
