// gv.cu: the F32 gemv family (gemv_kernel, gemv_pair_kernel, gemv_rows_kernel) against a warp-an-output kernel that
// keeps their sums term for term: each warp plays the block's V warps, lane l thread 32 v + l.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
constexpr int WARP = 32;
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, WARP);
    return x;
}
__device__ __forceinline__ float block_sum(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < int(blockDim.x) / WARP; ++k) s += part[k];
    __syncthreads();
    return s;
}
__device__ __forceinline__ float ldw(const float* w, size_t i) { return w[i]; }
template<typename W>
__global__ void gemv_kernel(const W* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int n_in,
                            int n_out, int rows_per_x) {
    __shared__ float part[32];
    const int o = blockIdx.x;
    const size_t tok = blockIdx.y;
    const W* wr = w + size_t(o) * n_in;
    const float* xr = x + (tok * size_t(n_out / rows_per_x) + size_t(o / rows_per_x)) * n_in;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) acc += ldw(wr, i) * xr[i];
    acc = block_sum(acc, part);
    if (threadIdx.x == 0) y[tok * n_out + o] = acc;
}
template<typename W>
__global__ void gemv_pair_kernel(const W* __restrict__ w1, const W* __restrict__ w2, const float* __restrict__ x,
                                 float* __restrict__ y1, float* __restrict__ y2, int n_in, int n_out1, int n_out2) {
    __shared__ float part[32];
    const bool second = int(blockIdx.x) >= n_out1;
    const int o = second ? int(blockIdx.x) - n_out1 : int(blockIdx.x);
    const int n_out = second ? n_out2 : n_out1;
    const size_t tok = blockIdx.y;
    const W* wr = (second ? w2 : w1) + size_t(o) * n_in;
    const float* xr = x + tok * n_in;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n_in; i += blockDim.x) acc += ldw(wr, i) * xr[i];
    acc = block_sum(acc, part);
    if (threadIdx.x == 0) (second ? y2 : y1)[tok * n_out + o] = acc;
}
constexpr int GEMV_ROWS = 16, GEMV_VALS = 8;
template<typename W>
__global__ void gemv_rows_kernel(const W* __restrict__ w1, const W* __restrict__ w2, const float* __restrict__ x,
                                 float* __restrict__ y1, float* __restrict__ y2, int n_in, int n_out1, int n_out2,
                                 int rows) {
    __shared__ float part[32][GEMV_ROWS];
    const bool second = int(blockIdx.x) >= n_out1;
    const int o = second ? int(blockIdx.x) - n_out1 : int(blockIdx.x);
    const int n_out = second ? n_out2 : n_out1;
    const W* wr = (second ? w2 : w1) + size_t(o) * n_in;
    float wv[GEMV_VALS];
#pragma unroll
    for (int k = 0; k < GEMV_VALS; ++k) {
        const int i = int(threadIdx.x) + k * int(blockDim.x);
        wv[k] = i < n_in ? ldw(wr, i) : 0.0f;
    }
    for (int t = 0; t < rows; ++t) {
        const float* xr = x + size_t(t) * n_in;
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < GEMV_VALS; ++k) {
            const int i = int(threadIdx.x) + k * int(blockDim.x);
            if (i < n_in) acc += wv[k] * xr[i];
        }
        acc = warp_sum(acc);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5][t] = acc;
    }
    __syncthreads();
    if (int(threadIdx.x) < rows) {
        float s = 0.0f;
        for (int k = 0; k < int(blockDim.x) / WARP; ++k) s += part[k][threadIdx.x];
        (second ? y2 : y1)[size_t(threadIdx.x) * n_out + o] = s;
    }
}
int sum_threads(int n) {
    int threads = 128;
    while (threads < 1024 && threads * 4 < n) threads *= 2;
    return threads;
}

// ---- the warp kernel ----
// block_sum's result for V warps' values a[v] (lane l holding thread 32 v + l's): each warp's butterfly, then the
// warps' sums in order from 0.  The butterflies go V at a time: at each of the first log2(V) levels a lane keeps half
// of its values, the half its partner does not, and adds the partner's; a + b is b + a, so every value is the one the
// warp's own butterfly has.  After them lane (v << (5 - log2 V)) holds warp v's sum.
template <int V>
__device__ __forceinline__ float vsum(float (&a)[V], int lane) {
    constexpr int L = V >= 32 ? 5 : V >= 16 ? 4 : V >= 8 ? 3 : V >= 4 ? 2 : V >= 2 ? 1 : 0;
#pragma unroll
    for (int l = 0; l < L; ++l) {
        const int o = 16 >> l, half = (V >> l) / 2;
        const bool up = lane & o;
#pragma unroll
        for (int j = 0; j < half; ++j) {
            const float send = up ? a[j] : a[j + half], keep = up ? a[j + half] : a[j];
            a[j] = keep + __shfl_xor_sync(0xffffffff, send, o, WARP);
        }
    }
    float b = a[0];
#pragma unroll
    for (int o = 16 >> L; o > 0; o >>= 1) b += __shfl_xor_sync(0xffffffff, b, o, WARP);
    float s = 0.0f;
#pragma unroll
    for (int v = 0; v < V; ++v) s += __shfl_sync(0xffffffff, b, v << (5 - L), WARP);
    return s;
}

// gemv_kernel (rows_per_x), gemv_pair_kernel and gemv_rows_kernel in one: a warp an output of either matrix, every
// token's sum against it.  V = sum_threads(n_in) / 32, K terms a thread at most.
template <int V, int K>
__global__ void __launch_bounds__(128)
gemv_warp_kernel(const float* __restrict__ w1, const float* __restrict__ w2, const float* __restrict__ x,
                 float* __restrict__ y1, float* __restrict__ y2, int n_in, int n_out1, int n_out2, int per1, int rows) {
    const int lane = threadIdx.x & 31, wpb = blockDim.x / 32;
    const int all = n_out1 + n_out2;
    for (int it = blockIdx.x * wpb + int(threadIdx.x / 32); it < all; it += gridDim.x * wpb) {
        const bool second = it >= n_out1;
        const int o = second ? it - n_out1 : it, n_out = second ? n_out2 : n_out1, per = second ? n_out2 : per1;
        const float* wr = (second ? w2 : w1) + size_t(o) * n_in;
        float wv[V * K];
#pragma unroll
        for (int m = 0; m < V * K; ++m) {
            const int i = lane + 32 * m;
            wv[m] = i < n_in ? __ldg(wr + i) : 0.0f;
        }
        for (int t = 0; t < rows; ++t) {
            const float* xr = x + (size_t(t) * size_t(n_out / per) + size_t(o / per)) * n_in;
            float a[V];
#pragma unroll
            for (int v = 0; v < V; ++v) {
                a[v] = 0.0f;
#pragma unroll
                for (int k = 0; k < K; ++k) {
                    const int m = v + V * k, i = lane + 32 * m;
                    if (i < n_in) a[v] += wv[m] * __ldg(xr + i);
                }
            }
            const float s = vsum<V>(a, lane);
            if (lane == 0) (second ? y2 : y1)[size_t(t) * n_out + o] = s;
        }
    }
}


// R warps an output, warp r playing the block's warps [r V / R, (r + 1) V / R): each a butterfly, then the V warp
// sums in order from 0, through shared memory, as block_sum and gemv_rows_kernel take them.
template <int V, int R, int K>
__global__ void __launch_bounds__(R * 32)
gemv_split_kernel(const float* __restrict__ w1, const float* __restrict__ w2, const float* __restrict__ x,
                  float* __restrict__ y1, float* __restrict__ y2, int n_in, int n_out1, int n_out2, int per1, int rows) {
    constexpr int VR = V / R;
    __shared__ float part[V][16];
    const int lane = threadIdx.x & 31, r = threadIdx.x / 32;
    const int it = blockIdx.x;
    const bool second = it >= n_out1;
    const int o = second ? it - n_out1 : it, n_out = second ? n_out2 : n_out1, per = second ? n_out2 : per1;
    const float* wr = (second ? w2 : w1) + size_t(o) * n_in;
    float wv[VR * K];
#pragma unroll
    for (int k = 0; k < K; ++k)
#pragma unroll
        for (int u = 0; u < VR; ++u) {
            const int i = lane + 32 * (r * VR + u + V * k);
            wv[u + VR * k] = i < n_in ? __ldg(wr + i) : 0.0f;
        }
    for (int t = 0; t < rows; ++t) {
        const float* xr = x + (size_t(t) * size_t(n_out / per) + size_t(o / per)) * n_in;
        float a[VR];
#pragma unroll
        for (int u = 0; u < VR; ++u) {
            a[u] = 0.0f;
#pragma unroll
            for (int k = 0; k < K; ++k) {
                const int i = lane + 32 * (r * VR + u + V * k);
                if (i < n_in) a[u] += wv[u + VR * k] * __ldg(xr + i);
            }
        }
        // VR butterflies at once (vsum's levels), then lane (u << (5 - L)) has warp r VR + u's sum
        constexpr int L = VR >= 32 ? 5 : VR >= 16 ? 4 : VR >= 8 ? 3 : VR >= 4 ? 2 : VR >= 2 ? 1 : 0;
#pragma unroll
        for (int l = 0; l < L; ++l) {
            const int off = 16 >> l, half = (VR >> l) / 2;
            const bool up = lane & off;
#pragma unroll
            for (int j = 0; j < half; ++j) {
                const float send = up ? a[j] : a[j + half], keep = up ? a[j + half] : a[j];
                a[j] = keep + __shfl_xor_sync(0xffffffff, send, off, WARP);
            }
        }
        float b = a[0];
#pragma unroll
        for (int off = 16 >> L; off > 0; off >>= 1) b += __shfl_xor_sync(0xffffffff, b, off, WARP);
        if ((lane & ((1 << (5 - L)) - 1)) == 0) part[r * VR + (lane >> (5 - L))][t] = b;
    }
    __syncthreads();
    if (int(threadIdx.x) < rows) {
        float s = 0.0f;
#pragma unroll
        for (int v = 0; v < V; ++v) s += part[v][threadIdx.x];
        (second ? y2 : y1)[size_t(threadIdx.x) * n_out + o] = s;
    }
}
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)
template <int V, int K>
int warp_blocks() {
    int occ = 0, dev = 0, sms = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, gemv_warp_kernel<V, K>, 128, 0);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    return occ * sms;
}
template <int V, int K>
void warp_run(const float* w1, const float* w2, const float* x, float* y1, float* y2, int n_in, int n1, int n2, int per1, int rows, int blocks) {
    const int need = (n1 + n2 + 3) / 4;
    gemv_warp_kernel<V, K><<<need < blocks ? need : blocks, 128>>>(w1, w2, x, y1, y2, n_in, n1, n2, per1, rows);
}
int main() {
    srand(3);
    auto rnd = [] { return float(rand()) / RAND_MAX * 2.f - 1.f; };
    const int COP = 8;
    struct Case { const char* name; int n_in, n1, n2, rows; };
    Case cs[] = {{"router 2048x256", 2048, 256, 0, 1}, {"router 2 tokens", 2048, 256, 0, 2},
                 {"shared gate 2048x1", 2048, 1, 0, 1}, {"alpha+beta 2048x(32+32)", 2048, 32, 32, 1},
                 {"alpha+beta 2 tokens", 2048, 32, 32, 2}, {"two routers 2048x(256+256)", 2048, 256, 256, 1},
                 {"router 4 tokens", 2048, 256, 0, 4}};
    cudaEvent_t ea, eb; cudaEventCreate(&ea); cudaEventCreate(&eb);
    for (const Case& c : cs) {
        const size_t wn = size_t(c.n_in) * (c.n1 + c.n2);
        std::vector<float> hw(wn), hx(size_t(c.n_in) * c.rows);
        for (auto& v : hw) v = rnd() * 0.05f;
        for (auto& v : hx) v = rnd();
        float *w, *x, *ya, *yb;
        CK(cudaMalloc(&w, wn * 4 * COP)); CK(cudaMalloc(&x, hx.size() * 4));
        CK(cudaMalloc(&ya, size_t(c.n1 + c.n2) * c.rows * 4)); CK(cudaMalloc(&yb, size_t(c.n1 + c.n2) * c.rows * 4));
        for (int k = 0; k < COP; ++k) CK(cudaMemcpy(w + wn * k, hw.data(), wn * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        const int th = sum_threads(c.n_in);
        auto ref = [&](int k) {
            const float* w1 = w + wn * k; const float* w2 = w1 + size_t(c.n_in) * c.n1;
            if (c.n2 == 0) {
                if (c.rows >= 2) gemv_rows_kernel<float><<<c.n1, th>>>(w1, w1, x, ya, ya, c.n_in, c.n1, 0, c.rows);
                else gemv_kernel<float><<<dim3(c.n1, c.rows), th>>>(w1, x, ya, c.n_in, c.n1, c.n1);
            } else {
                if (c.rows >= 2) gemv_rows_kernel<float><<<c.n1 + c.n2, th>>>(w1, w2, x, ya, ya + c.n1 * c.rows, c.n_in, c.n1, c.n2, c.rows);
                else gemv_pair_kernel<float><<<dim3(c.n1 + c.n2, c.rows), th>>>(w1, w2, x, ya, ya + c.n1 * c.rows, c.n_in, c.n1, c.n2);
            }
        };
        const int blocks = warp_blocks<16, 4>();
        auto mine = [&](int k) {
            const float* w1 = w + wn * k; const float* w2 = w1 + size_t(c.n_in) * c.n1;
            warp_run<16, 4>(w1, w2, x, yb, yb + c.n1 * c.rows, c.n_in, c.n1, c.n2, c.n1, c.rows, blocks);
        };
        ref(0); mine(0); CK(cudaDeviceSynchronize());
        std::vector<float> ra(size_t(c.n1 + c.n2) * c.rows), rb(ra.size());
        CK(cudaMemcpy(ra.data(), ya, ra.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rb.data(), yb, rb.size() * 4, cudaMemcpyDeviceToHost));
        int diff = 0; for (size_t i = 0; i < ra.size(); ++i) diff += memcmp(&ra[i], &rb[i], 4) != 0;
        auto split = [&](int k, int R) {
            const float* w1 = w + wn * k; const float* w2 = w1 + size_t(c.n_in) * c.n1;
            float* y = yb;
            if (R == 2) gemv_split_kernel<16, 2, 4><<<c.n1 + c.n2, 64>>>(w1, w2, x, y, y + c.n1 * c.rows, c.n_in, c.n1, c.n2, c.n1, c.rows);
            if (R == 4) gemv_split_kernel<16, 4, 4><<<c.n1 + c.n2, 128>>>(w1, w2, x, y, y + c.n1 * c.rows, c.n_in, c.n1, c.n2, c.n1, c.rows);
            if (R == 8) gemv_split_kernel<16, 8, 4><<<c.n1 + c.n2, 256>>>(w1, w2, x, y, y + c.n1 * c.rows, c.n_in, c.n1, c.n2, c.n1, c.rows);
            if (R == 16) gemv_split_kernel<16, 16, 4><<<c.n1 + c.n2, 512>>>(w1, w2, x, y, y + c.n1 * c.rows, c.n_in, c.n1, c.n2, c.n1, c.rows);
        };
        printf("%-28s now", c.name);
        for (int which = 0; which < 6; ++which) {
            const int Rs[6] = {0, 0, 2, 4, 8, 16};
            auto go = [&](int k) { if (which == 0) ref(k); else if (which == 1) mine(k); else split(k, Rs[which]); };
            go(0); CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(rb.data(), which == 0 ? ya : yb, rb.size() * 4, cudaMemcpyDeviceToHost));
            int d2 = 0; for (size_t i = 0; i < ra.size(); ++i) d2 += memcmp(&ra[i], &rb[i], 4) != 0;
            const int N = 400;
            for (int it = 0; it < 20; ++it) go(it % COP);
            cudaEventRecord(ea);
            for (int it = 0; it < N; ++it) go(it % COP);
            cudaEventRecord(eb); CK(cudaEventSynchronize(eb));
            float ms; cudaEventElapsedTime(&ms, ea, eb);
            const double us = ms * 1000 / N;
            printf(" | %s %6.1f us %5.1f GB/s%s", which == 0 ? "" : which == 1 ? "warp" : Rs[which] == 2 ? "R2" : Rs[which] == 4 ? "R4" : Rs[which] == 8 ? "R8" : "R16",
                   us, wn * 4 / us / 1e3, d2 ? " DIFF" : "");
        }
        printf("  (warp kernel differs on %d)\n", diff);
        cudaFree(w); cudaFree(x); cudaFree(ya); cudaFree(yb);
    }
    cudaFuncAttributes at; cudaFuncGetAttributes(&at, gemv_split_kernel<16, 4, 4>);
    printf("gemv_split_kernel<16,4,4>: %d registers\n", at.numRegs);
    cudaFuncGetAttributes(&at, gemv_split_kernel<16, 2, 4>);
    printf("gemv_split_kernel<16,2,4>: %d registers\n", at.numRegs);
}
