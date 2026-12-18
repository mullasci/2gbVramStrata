// gdn.cu: gdn_state_reg_kernel<4> (Qwen3.6: dim 128, 32 value heads, 16 key heads) at other block sizes.
// A warp's column and arithmetic do not change with the block, so every variant must give the same bits.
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
__device__ __forceinline__ float* snap_of(float* snap, size_t stride, unsigned snaps, int row) {
    return row < 32 && (snaps >> row & 1u) ? snap + size_t(__popc(snaps & ((1u << row) - 1u))) * stride : nullptr;
}
template <int PER>
__device__ __forceinline__ void gdn_state_reg_body(const float* __restrict__ qkv, const float* __restrict__ decay,
                                                   const float* __restrict__ share, float* __restrict__ s,
                                                   float* __restrict__ out, int dim, int n_head, int k_heads, int rows,
                                                   float* __restrict__ snap, size_t stride, unsigned snaps) {
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = blockIdx.x / per_head, hk = h % k_heads;
    const int j = (blockIdx.x % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = size_t(dim) * k_heads, d_inner = size_t(dim) * n_head, row_n = 2 * keys + d_inner;
    const size_t mine = (size_t(h) * dim + j) * dim;
    float* col = s + mine;
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * WARP];
    float qa[PER], ka[PER], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + size_t(row) * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = x[size_t(hk) * dim + lane + k * WARP];
            kk[k] = x[keys + size_t(hk) * dim + lane + k * WARP];
        }
        v = x[2 * keys + size_t(h) * dim + j];
        dc = decay[size_t(row) * n_head + h];
        sh = share[size_t(row) * n_head + h];
    };
    if (rows > 0) fetch(0, qa, ka, va, da, sa);
    for (int row = 0; row < rows; ++row) {
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (row + 1 < rows) fetch(row + 1, qb, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = __fmaf_rn(__fmul_rn(da, c[k]), ka[k], sk);
        sk = warp_sum(sk);
        const float d = __fmul_rn(__fsub_rn(va, sk), sa);
        float o = 0.0f;
        float* m = snap_of(snap, stride, snaps, row);
        if (m) m += mine;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int i = lane + k * WARP;
            const float n = __fmaf_rn(da, c[k], __fmul_rn(ka[k], d));
            c[k] = n;
            if (m) m[i] = n;
            o = __fmaf_rn(n, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) out[size_t(row) * d_inner + size_t(h) * dim + j] = o;
#pragma unroll
        for (int k = 0; k < PER; ++k) qa[k] = qb[k], ka[k] = kb[k];
        va = vb, da = db, sa = sb;
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) col[lane + k * WARP] = c[k];
}
template <int PER, int TH, int MINB>
__global__ void __launch_bounds__(TH, MINB)
k_gdn(const float* qkv, const float* decay, const float* share, float* s, float* out, int dim, int n_head, int k_heads,
      int rows, float* snap, size_t stride, unsigned snaps) {
    gdn_state_reg_body<PER>(qkv, decay, share, s, out, dim, n_head, k_heads, rows, snap, stride, snaps);
}

// COLS columns a warp, every read of them issued before the first sum: the same arithmetic a column.
template <int PER, int COLS>
__device__ __forceinline__ void gdn_cols_body(const float* __restrict__ qkv, const float* __restrict__ decay,
                                              const float* __restrict__ share, float* __restrict__ s,
                                              float* __restrict__ out, int dim, int n_head, int k_heads, int rows,
                                              float* __restrict__ snap, size_t stride, unsigned snaps) {
    const int wpb = int(blockDim.x / WARP), per_head = dim / (wpb * COLS);
    const int h = blockIdx.x / per_head, hk = h % k_heads;
    const int j0 = (blockIdx.x % per_head) * wpb * COLS + int(threadIdx.x / WARP) * COLS;
    const int lane = threadIdx.x & (WARP - 1);
    const size_t keys = size_t(dim) * k_heads, d_inner = size_t(dim) * n_head, row_n = 2 * keys + d_inner;
    const size_t mine = (size_t(h) * dim + j0) * dim;
    float* col = s + mine;
    float c[COLS][PER];
#pragma unroll
    for (int cc = 0; cc < COLS; ++cc)
#pragma unroll
        for (int k = 0; k < PER; ++k) c[cc][k] = col[size_t(cc) * dim + lane + k * WARP];
    float qa[PER], ka[PER], va[COLS], da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float* v, float& dc, float& sh) {
        const float* x = qkv + size_t(row) * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = x[size_t(hk) * dim + lane + k * WARP];
            kk[k] = x[keys + size_t(hk) * dim + lane + k * WARP];
        }
#pragma unroll
        for (int cc = 0; cc < COLS; ++cc) v[cc] = x[2 * keys + size_t(h) * dim + j0 + cc];
        dc = decay[size_t(row) * n_head + h];
        sh = share[size_t(row) * n_head + h];
    };
    if (rows > 0) fetch(0, qa, ka, va, da, sa);
    for (int row = 0; row < rows; ++row) {
        float qb[PER], kb[PER], vb[COLS], db = 0.0f, sb = 0.0f;
        if (row + 1 < rows) fetch(row + 1, qb, kb, vb, db, sb);
        float sk[COLS], o[COLS];
#pragma unroll
        for (int cc = 0; cc < COLS; ++cc) {
            sk[cc] = 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k) sk[cc] = __fmaf_rn(__fmul_rn(da, c[cc][k]), ka[k], sk[cc]);
        }
#pragma unroll
        for (int off = WARP / 2; off > 0; off >>= 1)
#pragma unroll
            for (int cc = 0; cc < COLS; ++cc) sk[cc] += __shfl_xor_sync(0xffffffff, sk[cc], off, WARP);
        float* m = snap_of(snap, stride, snaps, row);
        if (m) m += mine;
#pragma unroll
        for (int cc = 0; cc < COLS; ++cc) {
            const float d = __fmul_rn(__fsub_rn(va[cc], sk[cc]), sa);
            o[cc] = 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int i = lane + k * WARP;
                const float n = __fmaf_rn(da, c[cc][k], __fmul_rn(ka[k], d));
                c[cc][k] = n;
                if (m) m[size_t(cc) * dim + i] = n;
                o[cc] = __fmaf_rn(n, qa[k], o[cc]);
            }
        }
#pragma unroll
        for (int off = WARP / 2; off > 0; off >>= 1)
#pragma unroll
            for (int cc = 0; cc < COLS; ++cc) o[cc] += __shfl_xor_sync(0xffffffff, o[cc], off, WARP);
        if (lane < COLS) {
            float mine_o = o[0];
#pragma unroll
            for (int cc = 1; cc < COLS; ++cc) if (lane == cc) mine_o = o[cc];
            out[size_t(row) * d_inner + size_t(h) * dim + j0 + lane] = mine_o;
        }
#pragma unroll
        for (int k = 0; k < PER; ++k) qa[k] = qb[k], ka[k] = kb[k];
#pragma unroll
        for (int cc = 0; cc < COLS; ++cc) va[cc] = vb[cc];
        da = db, sa = sb;
    }
#pragma unroll
    for (int cc = 0; cc < COLS; ++cc)
#pragma unroll
        for (int k = 0; k < PER; ++k) col[size_t(cc) * dim + lane + k * WARP] = c[cc][k];
}
template <int PER, int COLS, int TH, int MINB>
__global__ void __launch_bounds__(TH, MINB)
k_cols(const float* qkv, const float* decay, const float* share, float* s, float* out, int dim, int n_head, int k_heads,
       int rows, float* snap, size_t stride, unsigned snaps) {
    gdn_cols_body<PER, COLS>(qkv, decay, share, s, out, dim, n_head, k_heads, rows, snap, stride, snaps);
}
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)
typedef void (*KF)(const float*, const float*, const float*, float*, float*, int, int, int, int, float*, size_t, unsigned);
struct V { const char* name; KF f; int th; int cols; };
int main(int argc, char** argv) {
    const int dim = 128, nh = 32, kh = 16, COP = 6;
    const size_t sn = size_t(nh) * dim * dim, row_n = (2 * size_t(kh) + nh) * dim;
    const int rows_max = 2;
    std::vector<float> hq(row_n * rows_max), hd(nh * rows_max), hs(nh * rows_max), hst(sn);
    srand(1);
    auto rnd = [] { return float(rand()) / RAND_MAX * 2.f - 1.f; };
    for (auto& v : hq) v = rnd() * 0.1f;
    for (auto& v : hd) v = 0.9f + 0.1f * (rnd() + 1) / 2;
    for (auto& v : hs) v = (rnd() + 1) / 2;
    for (auto& v : hst) v = rnd();
    float *q, *d, *sh, *st, *out, *snap, *st0;
    CK(cudaMalloc(&q, hq.size() * 4)); CK(cudaMalloc(&d, hd.size() * 4)); CK(cudaMalloc(&sh, hs.size() * 4));
    CK(cudaMalloc(&st, sn * 4 * COP)); CK(cudaMalloc(&st0, sn * 4)); CK(cudaMalloc(&out, size_t(nh) * dim * rows_max * 4));
    CK(cudaMalloc(&snap, sn * 4 * COP));
    CK(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d, hd.data(), hd.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(sh, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(st0, hst.data(), sn * 4, cudaMemcpyHostToDevice));
    V vs[] = {{"32w (as now)", k_gdn<4, 1024, 1>, 1024, 1}, {"4w", k_gdn<4, 128, 1>, 128, 1},
              {"8w min6", k_gdn<4, 256, 6>, 256, 1},
              {"c2 4w", k_cols<4, 2, 128, 1>, 128, 2}, {"c2 8w", k_cols<4, 2, 256, 1>, 256, 2},
              {"c4 2w", k_cols<4, 4, 64, 1>, 64, 4}, {"c4 4w", k_cols<4, 4, 128, 1>, 128, 4},
              {"c4 8w", k_cols<4, 4, 256, 1>, 256, 4}, {"c8 2w", k_cols<4, 8, 64, 1>, 64, 8},
              {"c8 4w", k_cols<4, 8, 128, 1>, 128, 8}, {"c2 1w", k_cols<4, 2, 32, 1>, 32, 2},
              {"c4 1w", k_cols<4, 4, 32, 1>, 32, 4}};
    const int NV = sizeof(vs) / sizeof(vs[0]);
    std::vector<std::vector<float>> ref_s(4), ref_o(4), ref_m(4);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int vi = 0; vi < NV; ++vi) {
        cudaFuncAttributes at; cudaFuncGetAttributes(&at, vs[vi].f);
        int occ = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, vs[vi].f, vs[vi].th, 0);
        printf("%-14s regs %3d  blocks/SM %2d  warps/SM %2d\n", vs[vi].name, at.numRegs, occ, occ * vs[vi].th / 32);
        int ci = 0;
        for (int rows = 1; rows <= 2; ++rows) for (int sp = 0; sp <= 1; ++sp, ++ci) {
            const unsigned snaps = sp ? 1u : 0u;
            const int blocks = nh * (dim / (vs[vi].th / 32 * vs[vi].cols));
            // the bits: one call on a fresh state
            CK(cudaMemcpy(st, st0, sn * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemset(snap, 0, sn * 4)); CK(cudaMemset(out, 0, size_t(nh) * dim * rows_max * 4));
            vs[vi].f<<<blocks, vs[vi].th>>>(q, d, sh, st, out, dim, nh, kh, rows, sp ? snap : nullptr, sn, snaps);
            CK(cudaDeviceSynchronize());
            std::vector<float> s1(sn), o1(size_t(nh) * dim * rows_max), m1(sn);
            CK(cudaMemcpy(s1.data(), st, sn * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(o1.data(), out, o1.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(m1.data(), snap, sn * 4, cudaMemcpyDeviceToHost));
            bool same = true;
            if (vi == 0) { ref_s[ci] = s1; ref_o[ci] = o1; ref_m[ci] = m1; }
            else same = !memcmp(s1.data(), ref_s[ci].data(), sn * 4) && !memcmp(o1.data(), ref_o[ci].data(), o1.size() * 4) &&
                        !memcmp(m1.data(), ref_m[ci].data(), sn * 4);
            // the time: COP state copies in turn, past L2
            for (int c = 0; c < COP; ++c) CK(cudaMemcpy(st + sn * c, st0, sn * 4, cudaMemcpyDeviceToDevice));
            const int N = 300;
            for (int it = 0; it < 20; ++it)
                vs[vi].f<<<blocks, vs[vi].th>>>(q, d, sh, st + sn * (it % COP), out, dim, nh, kh, rows, sp ? snap + sn * (it % COP) : nullptr, sn, snaps);
            cudaEventRecord(a);
            for (int it = 0; it < N; ++it)
                vs[vi].f<<<blocks, vs[vi].th>>>(q, d, sh, st + sn * (it % COP), out, dim, nh, kh, rows, sp ? snap + sn * (it % COP) : nullptr, sn, snaps);
            cudaEventRecord(b); CK(cudaEventSynchronize(b));
            float ms; cudaEventElapsedTime(&ms, a, b);
            const double us = ms * 1000 / N, mb = (2.0 + sp) * sn * 4 / 1e6;
            printf("   rows %d snap %d: %7.1f us  %6.1f GB/s  bits %s\n", rows, sp, us, mb / us, same ? "same" : "DIFFER");
        }
    }
}
