// src/kernels/cuda/pascal_mmvq.cuh - decode matrix-vector products for Pascal cards with dp4a (compute capability 6.1:
// GTX 10 series, Tesla P4 / P40): Q4_K, Q5_K and Q6_K matrices of 512 to 4096 inputs, one or two columns a launch.
// Included by native_mmvq.cu inside its anonymous namespace (Q81Block, warp_sum, STRATA_DP4A); switched on by
// native_mmvq_set_pascal().  Written for the GTX 1050 2 GB of 2gbVramStrata (docs/BENCH-2GB.md, Appendix K).
//
// Why native_mmvq()'s kernels are slow there: they are llama.cpp's layout, a block of four warps a row.  A row of 2048
// inputs is 8 super-blocks, so each thread computes one 16-value piece and then the block reduces through shared
// memory behind a barrier; every piece re-reads its activation values and their scales, and recomputes the sums of
// those values with dp4a.  On a GTX 1050 they read Q4_K, Q5_K and Q6_K at 44-70 GB/s, of the 106 it reads plainly.
//
// Here:
//   * a warp owns a row.  Lane l takes super-block l / 4 + 8 s (s < n_in / 2048) and of it the quarter l % 4: for
//     Q4_K / Q5_K the 64 values of the sub-block pair l % 4, for Q6_K half (l % 4) / 2 and of each of its four runs
//     of 32 values the 16 at (l % 2) * 16.  A row of 512 or 1024 inputs is 2 or 4 super-blocks, 8 or 16 lanes: the
//     warp takes G = 4 or 2 rows side by side, lanes [32 g / G, 32 (g + 1) / G) row g, and the same activation;
//   * a lane reads its activation values once, with their q8_1 scales and (Q4_K / Q5_K) the exact integer sums of
//     their values, into registers, and they serve every row the warp computes;
//   * the grid is as many blocks as the card holds at once, and each warp walks the rows warp, warp + warps, ...;
//     U rows' weights are loaded before the first of them is computed, so a warp has U rows' reads in flight;
//   * Q4_K / Q5_K blocks (144 / 176 bytes) are read 16 bytes at a time; Q6_K blocks (210 bytes) are only 2-byte
//     aligned, so their 16-byte pieces are five aligned words shifted into place;
//   * a row's sum is a shuffle within the warp: no shared memory, no barrier;
//   * two matrices on one input go in one launch (run() with w2, the pair of native_mmvq_pair(), one column): rows
//     [0, n_out1) are the first's, the rest the second's, and a row's arithmetic is the same either way.  The pair is a
//     kernel of its own (P): picking a row's matrix in the one-matrix kernels made the Q6_K ones 8-20% slower.
// Measured on the GTX 1050 (106 GB/s read; pascal_mmvq_parity --bench): Q5_K 2048 x 8192 177 -> 116 us, Q6_K
// 4096 x 2048 121 -> 77 us, the Q4_K head 2048 x 248320 at two columns 6535 -> 2847 us (90-103 GB/s on the large
// matrices; 58-62 on those of 512 rows).  Qwen3.6's shared expert down, Q6_K 512 x 2048, 33.5 -> 9.6 us.
//
// The integer dots are exact; the products of the scales are added in another order than native_mmvq()'s, so the
// outputs are its to float rounding, not bitwise.  Every column of a call is bitwise what a one-column call gives (each
// column's arithmetic is its own), so a window's tokens come out as each would alone.
#pragma once

namespace pmv {

constexpr int kWarps = 4;   // a block's warps

__device__ __forceinline__ uint4 ldg4(const void* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }

// The activation values of the Q4_K / Q5_K quarter a lane takes: per column c and super-block s, the two q8_1 blocks
// 2p and 2p + 1 of the super-block, their scales, and scale * the exact sum of their values (the mins' term).
template<int NC, int SB>
struct X45 {
    int v[NC][SB][16];
    float d[NC][SB][2];
    float s[NC][SB][2];
};
template<int NC, int SB>
__device__ __forceinline__ void load_x45(X45<NC, SB>& xs, const Q81Block* __restrict__ x, int n_in, int lane, int sbl) {
    const int p = lane & 3;
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int s = 0; s < SB; ++s)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const Q81Block* b = x + std::size_t(c) * std::size_t(n_in / 32) + (sbl + 8 * s) * 8 + 2 * p + h;
                const int* q = reinterpret_cast<const int*>(b->qs);
                int sum = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int u = __ldg(q + i);
                    xs.v[c][s][8 * h + i] = u;
                    sum = STRATA_DP4A(0x01010101, u, sum);
                }
                const float d = __low2float(b->ds);
                xs.d[c][s][h] = d;
                xs.s[c][s][h] = d * float(sum);
            }
}

// The scales and mins of the pair p (sub-blocks 2p and 2p + 1) from a block's first 16 bytes (dm, then the 12 scale
// bytes), as ggml's get_scale_min_k4 reads them, without a branch.
__device__ __forceinline__ void pair_scales(const uint4& hd, int p, int& sa, int& ma, int& sb, int& mb) {
    const uint32_t s0 = hd.y, s1 = hd.z, s2 = hd.w;
    const uint32_t lo_s = s0 & 0x3f3f3f3fu, lo_m = s1 & 0x3f3f3f3fu;
    const uint32_t hi_s = (s2 & 0x0f0f0f0fu) | ((s0 & 0xc0c0c0c0u) >> 2);
    const uint32_t hi_m = ((s2 >> 4) & 0x0f0f0f0fu) | ((s1 & 0xc0c0c0c0u) >> 2);
    const uint32_t ws = p < 2 ? lo_s : hi_s, wm = p < 2 ? lo_m : hi_m;
    const int k = 16 * (p & 1);
    sa = int((ws >> k) & 0xffu);
    sb = int((ws >> (k + 8)) & 0xffu);
    ma = int((wm >> k) & 0xffu);
    mb = int((wm >> (k + 8)) & 0xffu);
}

// A row's sum over its lanes, LPR of them from a multiple of LPR (warp_sum's butterfly where LPR is 32).
template<int LPR>
__device__ __forceinline__ float row_sum(float v) {
#pragma unroll
    for (int o = LPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, WARP);
    return v;
}

// k45 for one matrix a warp a row (G 1, not P), as it was before G and P: see k6_one.
template<int NC, int SB, int U, bool Q5>
__launch_bounds__(kWarps * WARP)
__global__ void k45_one(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__ y, int n_in,
                    int n_out) {
    constexpr int BS = Q5 ? 176 : 144;
    constexpr int NL = Q5 ? 5 : 3;   // 16-byte reads a lane a super-block
    const int lane = int(threadIdx.x), p = lane & 3;
    const int warp = int(blockIdx.x) * kWarps + int(threadIdx.y), nw = int(gridDim.x) * kWarps;
    X45<NC, SB> xs;
    load_x45<NC, SB>(xs, x, n_in, lane, lane >> 2);
    const std::size_t row_bytes = std::size_t(n_in / 256) * BS;
#pragma unroll 1
    for (int r0 = warp; r0 < n_out; r0 += nw * U) {
        uint4 raw[U][SB][NL];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int row = min(r0 + u * nw, n_out - 1);   // past the last row: the last again, not written
#pragma unroll
            for (int s = 0; s < SB; ++s) {
                const uint8_t* blk = w + std::size_t(row) * row_bytes + std::size_t((lane >> 2) + 8 * s) * BS;
                raw[u][s][0] = ldg4(blk);
                if (Q5) {
                    raw[u][s][1] = ldg4(blk + 16);
                    raw[u][s][2] = ldg4(blk + 32);
                    raw[u][s][3] = ldg4(blk + 48 + 32 * p);
                    raw[u][s][NL - 1] = ldg4(blk + 64 + 32 * p);
                } else {
                    raw[u][s][1] = ldg4(blk + 16 + 32 * p);
                    raw[u][s][NL - 1] = ldg4(blk + 32 + 32 * p);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            float acc[NC] = {};
#pragma unroll
            for (int s = 0; s < SB; ++s) {
                const uint4& hd = raw[u][s][0];
                int sa, ma, sb, mb;
                pair_scales(hd, p, sa, ma, sb, mb);
                const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&hd.x));
                const uint4& l0 = raw[u][s][NL - 2];
                const uint4& l1 = raw[u][s][NL - 1];
                const int ql[8] = {int(l0.x), int(l0.y), int(l0.z), int(l0.w), int(l1.x), int(l1.y), int(l1.z), int(l1.w)};
                int qh[8] = {};
                if (Q5) {
                    const uint4& h0 = raw[u][s][1];
                    const uint4& h1 = raw[u][s][2];
                    const int t[8] = {int(h0.x), int(h0.y), int(h0.z), int(h0.w), int(h1.x), int(h1.y), int(h1.z), int(h1.w)};
#pragma unroll
                    for (int i = 0; i < 8; ++i) qh[i] = t[i] >> (2 * p);   // bit 0: sub-block 2p, bit 1: 2p + 1
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int da = 0, db = 0;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int va = ql[i] & 0x0f0f0f0f, vb = (ql[i] >> 4) & 0x0f0f0f0f;
                        if (Q5) {
                            va |= (qh[i] << 4) & 0x10101010;
                            vb |= (qh[i] << 3) & 0x10101010;
                        }
                        da = STRATA_DP4A(va, xs.v[c][s][i], da);
                        db = STRATA_DP4A(vb, xs.v[c][s][8 + i], db);
                    }
                    acc[c] += dm.x * (xs.d[c][s][0] * float(da * sa) + xs.d[c][s][1] * float(db * sb)) -
                              dm.y * (xs.s[c][s][0] * float(ma) + xs.s[c][s][1] * float(mb));
                }
            }
            const int row = r0 + u * nw;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = warp_sum(acc[c]);
                if (lane == 0 && row < n_out) y[std::size_t(c) * std::size_t(n_out) + row] = v;
            }
        }
    }
}

// Row `row` of column c: the first matrix's (y, n_out1 rows a column) or, in a pair (P), the second's (y2, the rest).
template<bool P>
__device__ __forceinline__ void put(float* y, float* y2, int n_out, int n_out1, int c, int row, float v) {
    if (!P || row < n_out1) y[std::size_t(c) * std::size_t(n_out1) + row] = v;
    else y2[std::size_t(c) * std::size_t(n_out - n_out1) + (row - n_out1)] = v;
}

// The first byte of a row: the first matrix's, or in a pair (P) the second's past its n_out1 rows.
template<bool P>
__device__ __forceinline__ const uint8_t* row_at(const uint8_t* w, const uint8_t* w2, int row, int n_out1,
                                                 std::size_t row_bytes) {
    return !P || row < n_out1 ? w + std::size_t(row) * row_bytes : w2 + std::size_t(row - n_out1) * row_bytes;
}

// Q4_K (Q5 false: 144-byte blocks, dm, scales, qs) and Q5_K (176: dm, scales, qh, qs).  G rows a warp side by side
// (n_in 2048 / G; SB 1 where G > 1).
template<int NC, int SB, int U, bool Q5, int G = 1, bool P = false>
__launch_bounds__(kWarps * WARP)
__global__ void k45(const uint8_t* __restrict__ w, const uint8_t* __restrict__ w2, const Q81Block* __restrict__ x,
                    float* __restrict__ y, float* __restrict__ y2, int n_in, int n_out, int n_out1) {
    static_assert(G == 1 || SB == 1, "a warp takes several rows only of one super-block a lane");
    constexpr int BS = Q5 ? 176 : 144;
    constexpr int NL = Q5 ? 5 : 3;   // 16-byte reads a lane a super-block
    constexpr int LPR = WARP / G;    // lanes a row
    const int lane = int(threadIdx.x), p = lane & 3;
    const int g = G == 1 ? 0 : lane / LPR, sbl = G == 1 ? lane >> 2 : (lane & (LPR - 1)) >> 2;
    const int warp = int(blockIdx.x) * kWarps + int(threadIdx.y), nw = int(gridDim.x) * kWarps;
    X45<NC, SB> xs;
    load_x45<NC, SB>(xs, x, n_in, lane, sbl);
    const std::size_t row_bytes = std::size_t(n_in / 256) * BS;
    const int units = (n_out + G - 1) / G;   // a warp's G rows at a time
#pragma unroll 1
    for (int r0 = warp; r0 < units; r0 += nw * U) {
        uint4 raw[U][SB][NL];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int row = min((r0 + u * nw) * G + g, n_out - 1);   // past the last row: the last again, not written
            const uint8_t* wrow = row_at<P>(w, w2, row, n_out1, row_bytes);
#pragma unroll
            for (int s = 0; s < SB; ++s) {
                const uint8_t* blk = wrow + std::size_t(sbl + 8 * s) * BS;
                raw[u][s][0] = ldg4(blk);
                if (Q5) {
                    raw[u][s][1] = ldg4(blk + 16);
                    raw[u][s][2] = ldg4(blk + 32);
                    raw[u][s][3] = ldg4(blk + 48 + 32 * p);
                    raw[u][s][NL - 1] = ldg4(blk + 64 + 32 * p);
                } else {
                    raw[u][s][1] = ldg4(blk + 16 + 32 * p);
                    raw[u][s][NL - 1] = ldg4(blk + 32 + 32 * p);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            float acc[NC] = {};
#pragma unroll
            for (int s = 0; s < SB; ++s) {
                const uint4& hd = raw[u][s][0];
                int sa, ma, sb, mb;
                pair_scales(hd, p, sa, ma, sb, mb);
                const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&hd.x));
                const uint4& l0 = raw[u][s][NL - 2];
                const uint4& l1 = raw[u][s][NL - 1];
                const int ql[8] = {int(l0.x), int(l0.y), int(l0.z), int(l0.w), int(l1.x), int(l1.y), int(l1.z), int(l1.w)};
                int qh[8] = {};
                if (Q5) {
                    const uint4& h0 = raw[u][s][1];
                    const uint4& h1 = raw[u][s][2];
                    const int t[8] = {int(h0.x), int(h0.y), int(h0.z), int(h0.w), int(h1.x), int(h1.y), int(h1.z), int(h1.w)};
#pragma unroll
                    for (int i = 0; i < 8; ++i) qh[i] = t[i] >> (2 * p);   // bit 0: sub-block 2p, bit 1: 2p + 1
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int da = 0, db = 0;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int va = ql[i] & 0x0f0f0f0f, vb = (ql[i] >> 4) & 0x0f0f0f0f;
                        if (Q5) {
                            va |= (qh[i] << 4) & 0x10101010;
                            vb |= (qh[i] << 3) & 0x10101010;
                        }
                        da = STRATA_DP4A(va, xs.v[c][s][i], da);
                        db = STRATA_DP4A(vb, xs.v[c][s][8 + i], db);
                    }
                    acc[c] += dm.x * (xs.d[c][s][0] * float(da * sa) + xs.d[c][s][1] * float(db * sb)) -
                              dm.y * (xs.s[c][s][0] * float(ma) + xs.s[c][s][1] * float(mb));
                }
            }
            const int row = (r0 + u * nw) * G + g;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = row_sum<LPR>(acc[c]);
                if ((G == 1 ? lane == 0 : (lane & (LPR - 1)) == 0) && row < n_out) put<P>(y, y2, n_out, n_out1, c, row, v);
            }
        }
    }
}

// 16 bytes from a 2-byte aligned address: the aligned words around them, shifted into place (the fifth word only when
// the address is not 4-byte aligned, so a read never passes the 16 bytes' last aligned word).
__device__ __forceinline__ void ld16_a2(const uint8_t* p, int out[4]) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* base = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
    const int sh = int(a & 3) * 8;
    uint32_t w[5];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = __ldg(base + i);
    w[4] = sh ? __ldg(base + 4) : 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = int(__funnelshift_r(w[i], w[i + 1], sh));
}

// The Q6_K values a lane takes: of half n = p / 2, the four runs of 32 (at 0, 32, 64, 96), 16 values of each at
// (p % 2) * 16, with each run's q8_1 scale.
template<int NC, int SB>
struct X6 {
    int v[NC][SB][16];
    float d[NC][SB][4];
};
template<int NC, int SB>
__device__ __forceinline__ void load_x6(X6<NC, SB>& xs, const Q81Block* __restrict__ x, int n_in, int lane, int sbl) {
    const int p = lane & 3, n = p >> 1, l0 = 16 * (p & 1);
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int s = 0; s < SB; ++s) {
            const int sb = sbl + 8 * s;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int v0 = 256 * sb + 128 * n + 32 * k + l0;
                const Q81Block* b = x + std::size_t(c) * std::size_t(n_in / 32) + v0 / 32;
                const int* q = reinterpret_cast<const int*>(b->qs) + (v0 % 32) / 4;
#pragma unroll
                for (int i = 0; i < 4; ++i) xs.v[c][s][4 * k + i] = __ldg(q + i);
                xs.d[c][s][k] = __low2float(b->ds);
            }
        }
}

// k6 for one matrix a warp a row (G 1, not P), as it was before G and P.  Written as one template with them, the
// one-column kernel of 4096 inputs got 96 registers from ptxas in place of 122, and took 87-97 us in place of 77-84,
// whatever the template's G-1 expressions were made to look like.
template<int NC, int SB, int U>
__launch_bounds__(kWarps * WARP)
__global__ void k6_one(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__ y, int n_in,
                   int n_out) {
    const int lane = int(threadIdx.x), p = lane & 3, n = p >> 1, h16 = p & 1;
    const int warp = int(blockIdx.x) * kWarps + int(threadIdx.y), nw = int(gridDim.x) * kWarps;
    X6<NC, SB> xs;
    load_x6<NC, SB>(xs, x, n_in, lane, lane >> 2);
    const std::size_t row_bytes = std::size_t(n_in / 256) * 210;
#pragma unroll 1
    for (int r0 = warp; r0 < n_out; r0 += nw * U) {
        int qa[U][SB][4], qb[U][SB][4], qh[U][SB][4], scw[U][SB];
        float dd[U][SB];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int row = min(r0 + u * nw, n_out - 1);
#pragma unroll
            for (int s = 0; s < SB; ++s) {
                const uint8_t* blk = w + std::size_t(row) * row_bytes + std::size_t((lane >> 2) + 8 * s) * 210;
                ld16_a2(blk + 64 * n + 16 * h16, qa[u][s]);        // ql[l]: values l (low 4 bits), l + 64 (high)
                ld16_a2(blk + 64 * n + 32 + 16 * h16, qb[u][s]);   // ql[l + 32]: values l + 32, l + 96
                ld16_a2(blk + 128 + 32 * n + 16 * h16, qh[u][s]);
                // the scales of the four runs: bytes 8n + h16 + {0, 2, 4, 6} of the 16 at 192
                const uintptr_t a = reinterpret_cast<uintptr_t>(blk + 192);
                const uint32_t* b4 = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
                const int sh = int(a & 3) * 8;
                const uint32_t w0 = __ldg(b4), w1 = __ldg(b4 + 1), w2 = __ldg(b4 + 2), w3 = __ldg(b4 + 3),
                               w4 = sh ? __ldg(b4 + 4) : 0u;
                // All four words shifted, then two picked: picking the words first and shifting only those got the
                // one-column kernel of 4096 inputs 80 registers from ptxas in place of 122, its second row's reads
                // after its first row's arithmetic, and 99 us in place of 84 on Q6_K 4096 x 2048.
                const uint32_t s0 = __funnelshift_r(w0, w1, sh), s1 = __funnelshift_r(w1, w2, sh),
                               s2 = __funnelshift_r(w2, w3, sh), s3 = __funnelshift_r(w3, w4, sh);
                const uint32_t lo = n ? s2 : s0, hi = n ? s3 : s1;
                scw[u][s] = int(__byte_perm(lo, hi, h16 ? 0x7531 : 0x6420));
                dd[u][s] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(blk + 208))));
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            float acc[NC] = {};
#pragma unroll
            for (int s = 0; s < SB; ++s) {
                const int sc0 = int(int8_t(scw[u][s] & 0xff)), sc2 = int(int8_t((scw[u][s] >> 8) & 0xff)),
                          sc4 = int(int8_t((scw[u][s] >> 16) & 0xff)), sc6 = int(int8_t((scw[u][s] >> 24) & 0xff));
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int a = qa[u][s][i], b = qb[u][s][i], h = qh[u][s][i];
                        const int v0 = __vsubss4((a & 0x0f0f0f0f) | ((h << 4) & 0x30303030), 0x20202020);
                        const int v1 = __vsubss4((b & 0x0f0f0f0f) | ((h << 2) & 0x30303030), 0x20202020);
                        const int v2 = __vsubss4(((a >> 4) & 0x0f0f0f0f) | (h & 0x30303030), 0x20202020);
                        const int v3 = __vsubss4(((b >> 4) & 0x0f0f0f0f) | ((h >> 2) & 0x30303030), 0x20202020);
                        d0 = STRATA_DP4A(v0, xs.v[c][s][i], d0);
                        d1 = STRATA_DP4A(v1, xs.v[c][s][4 + i], d1);
                        d2 = STRATA_DP4A(v2, xs.v[c][s][8 + i], d2);
                        d3 = STRATA_DP4A(v3, xs.v[c][s][12 + i], d3);
                    }
                    acc[c] += dd[u][s] * (xs.d[c][s][0] * float(d0 * sc0) + xs.d[c][s][1] * float(d1 * sc2) +
                                          xs.d[c][s][2] * float(d2 * sc4) + xs.d[c][s][3] * float(d3 * sc6));
                }
            }
            const int row = r0 + u * nw;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = warp_sum(acc[c]);
                if (lane == 0 && row < n_out) y[std::size_t(c) * std::size_t(n_out) + row] = v;
            }
        }
    }
}

// Q6_K: 210-byte blocks of ql[128], qh[64], int8 scales[16], fp16 d.  G rows a warp and P as in k45.
template<int NC, int SB, int U, int G = 1, bool P = false>
__launch_bounds__(kWarps * WARP)
__global__ void k6(const uint8_t* __restrict__ w, const uint8_t* __restrict__ w2, const Q81Block* __restrict__ x,
                   float* __restrict__ y, float* __restrict__ y2, int n_in, int n_out, int n_out1) {
    static_assert(G == 1 || SB == 1, "a warp takes several rows only of one super-block a lane");
    constexpr int LPR = WARP / G;
    const int lane = int(threadIdx.x), p = lane & 3, n = p >> 1, h16 = p & 1;
    const int g = G == 1 ? 0 : lane / LPR, sbl = G == 1 ? lane >> 2 : (lane & (LPR - 1)) >> 2;
    const int warp = int(blockIdx.x) * kWarps + int(threadIdx.y), nw = int(gridDim.x) * kWarps;
    X6<NC, SB> xs;
    load_x6<NC, SB>(xs, x, n_in, lane, sbl);
    const std::size_t row_bytes = std::size_t(n_in / 256) * 210;
    const int units = (n_out + G - 1) / G;
#pragma unroll 1
    for (int r0 = warp; r0 < units; r0 += nw * U) {
        int qa[U][SB][4], qb[U][SB][4], qh[U][SB][4], scw[U][SB];
        float dd[U][SB];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int row = min((r0 + u * nw) * G + g, n_out - 1);
            const uint8_t* wrow = row_at<P>(w, w2, row, n_out1, row_bytes);
#pragma unroll
            for (int s = 0; s < SB; ++s) {
                const uint8_t* blk = wrow + std::size_t(sbl + 8 * s) * 210;
                ld16_a2(blk + 64 * n + 16 * h16, qa[u][s]);        // ql[l]: values l (low 4 bits), l + 64 (high)
                ld16_a2(blk + 64 * n + 32 + 16 * h16, qb[u][s]);   // ql[l + 32]: values l + 32, l + 96
                ld16_a2(blk + 128 + 32 * n + 16 * h16, qh[u][s]);
                // the scales of the four runs: bytes 8n + h16 + {0, 2, 4, 6} of the 16 at 192
                const uintptr_t a = reinterpret_cast<uintptr_t>(blk + 192);
                const uint32_t* b4 = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
                const int sh = int(a & 3) * 8;
                const uint32_t w0 = __ldg(b4), w1 = __ldg(b4 + 1), w2 = __ldg(b4 + 2), w3 = __ldg(b4 + 3),
                               w4 = sh ? __ldg(b4 + 4) : 0u;
                // All four words shifted, then two picked: picking the words first and shifting only those got the
                // one-column kernel of 4096 inputs 80 registers from ptxas in place of 122, its second row's reads
                // after its first row's arithmetic, and 99 us in place of 84 on Q6_K 4096 x 2048.
                const uint32_t s0 = __funnelshift_r(w0, w1, sh), s1 = __funnelshift_r(w1, w2, sh),
                               s2 = __funnelshift_r(w2, w3, sh), s3 = __funnelshift_r(w3, w4, sh);
                const uint32_t lo = n ? s2 : s0, hi = n ? s3 : s1;
                scw[u][s] = int(__byte_perm(lo, hi, h16 ? 0x7531 : 0x6420));
                dd[u][s] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(blk + 208))));
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            float acc[NC] = {};
#pragma unroll
            for (int s = 0; s < SB; ++s) {
                const int sc0 = int(int8_t(scw[u][s] & 0xff)), sc2 = int(int8_t((scw[u][s] >> 8) & 0xff)),
                          sc4 = int(int8_t((scw[u][s] >> 16) & 0xff)), sc6 = int(int8_t((scw[u][s] >> 24) & 0xff));
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int a = qa[u][s][i], b = qb[u][s][i], h = qh[u][s][i];
                        const int v0 = __vsubss4((a & 0x0f0f0f0f) | ((h << 4) & 0x30303030), 0x20202020);
                        const int v1 = __vsubss4((b & 0x0f0f0f0f) | ((h << 2) & 0x30303030), 0x20202020);
                        const int v2 = __vsubss4(((a >> 4) & 0x0f0f0f0f) | (h & 0x30303030), 0x20202020);
                        const int v3 = __vsubss4(((b >> 4) & 0x0f0f0f0f) | ((h >> 2) & 0x30303030), 0x20202020);
                        d0 = STRATA_DP4A(v0, xs.v[c][s][i], d0);
                        d1 = STRATA_DP4A(v1, xs.v[c][s][4 + i], d1);
                        d2 = STRATA_DP4A(v2, xs.v[c][s][8 + i], d2);
                        d3 = STRATA_DP4A(v3, xs.v[c][s][12 + i], d3);
                    }
                    acc[c] += dd[u][s] * (xs.d[c][s][0] * float(d0 * sc0) + xs.d[c][s][1] * float(d1 * sc2) +
                                          xs.d[c][s][2] * float(d2 * sc4) + xs.d[c][s][3] * float(d3 * sc6));
                }
            }
            const int row = (r0 + u * nw) * G + g;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = row_sum<LPR>(acc[c]);
                if ((G == 1 ? lane == 0 : (lane & (LPR - 1)) == 0) && row < n_out) put<P>(y, y2, n_out, n_out1, c, row, v);
            }
        }
    }
}

// As many blocks as the card holds of `kernel` at once (a kernel's own count, kept per device in `cache`), never more
// than a warp for each `units` (a warp's rows at a time).
template<typename K>
unsigned grid(K kernel, std::atomic<int>* cache, int units) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        cudaGetLastError();
        dev = 0;
    }
    int b = cache[dev].load(std::memory_order_relaxed);
    if (b == 0) {
        int per_sm = 0, sms = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kWarps * WARP, 0) != cudaSuccess ||
            per_sm < 1) {
            cudaGetLastError();
            per_sm = 1;
        }
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms < 1) {
            cudaGetLastError();
            sms = 1;
        }
        b = per_sm * sms;
        cache[dev].store(b, std::memory_order_relaxed);
    }
    return unsigned(std::max(1, std::min(b, (units + kWarps - 1) / kWarps)));
}

// A launch's matrices: w's n_out1 rows into y, then w2's into y2 (w2 == w and n_out1 == n_out for one matrix).
struct Mats {
    const void *w, *w2;
    float *y, *y2;
    int n_out, n_out1;
};

template<int NC, int SB, int U, bool Q5, int G = 1, bool P = false>
void run45(const Mats& m, const Q81Block* x, int n_in, cudaStream_t s) {
    static std::atomic<int> cache[16];
    if constexpr (G == 1 && !P) {
        const auto kernel = k45_one<NC, SB, U, Q5>;
        kernel<<<grid(kernel, cache, m.n_out), dim3(WARP, kWarps), 0, s>>>(static_cast<const uint8_t*>(m.w), x, m.y, n_in,
                                                                          m.n_out);
    } else {
        const auto kernel = k45<NC, SB, U, Q5, G, P>;
        kernel<<<grid(kernel, cache, (m.n_out + G - 1) / G), dim3(WARP, kWarps), 0, s>>>(
            static_cast<const uint8_t*>(m.w), static_cast<const uint8_t*>(m.w2), x, m.y, m.y2, n_in, m.n_out, m.n_out1);
    }
}
template<int NC, int SB, int U, int G = 1, bool P = false>
void run6(const Mats& m, const Q81Block* x, int n_in, cudaStream_t s) {
    static std::atomic<int> cache[16];
    if constexpr (G == 1 && !P) {
        const auto kernel = k6_one<NC, SB, U>;
        kernel<<<grid(kernel, cache, m.n_out), dim3(WARP, kWarps), 0, s>>>(static_cast<const uint8_t*>(m.w), x, m.y, n_in,
                                                                          m.n_out);
    } else {
        const auto kernel = k6<NC, SB, U, G, P>;
        kernel<<<grid(kernel, cache, (m.n_out + G - 1) / G), dim3(WARP, kWarps), 0, s>>>(
            static_cast<const uint8_t*>(m.w), static_cast<const uint8_t*>(m.w2), x, m.y, m.y2, n_in, m.n_out, m.n_out1);
    }
}

// Whether these kernels take a matrix: its type and width, and alignment (16 bytes for Q4_K / Q5_K's reads).
inline bool takes(int type, const void* w, const void* x, int n_in, int n_out, int ncols) {
    if (type != 12 && type != 13 && type != 14) return false;
    if ((n_in != 512 && n_in != 1024 && n_in != 2048 && n_in != 4096) || n_out <= 0 || ncols < 1) return false;
    const uintptr_t wa = reinterpret_cast<uintptr_t>(w);
    return (type == 14 ? (wa & 1u) : (wa & 15u)) == 0 && (reinterpret_cast<uintptr_t>(x) & 3u) == 0;
}

// One column of two matrices on the same input in one launch: w's n_out1 rows into y, w2's n_out2 into y2.  U as run()
// has it for one column of the type and width.
inline void run_pair(int type, const void* w, const void* w2, const Q81Block* x, float* y, float* y2, int n_in,
                     int n_out1, int n_out2, cudaStream_t s) {
    const Mats m{w, w2, y, y2, n_out1 + n_out2, n_out1};
    switch (n_in) {
    case 512:
        type == 13 ? run45<1, 1, 2, true, 4, true>(m, x, n_in, s)
        : type == 12 ? run45<1, 1, 1, false, 4, true>(m, x, n_in, s) : run6<1, 1, 1, 4, true>(m, x, n_in, s);
        break;
    case 1024:
        type == 13 ? run45<1, 1, 2, true, 2, true>(m, x, n_in, s)
        : type == 12 ? run45<1, 1, 1, false, 2, true>(m, x, n_in, s) : run6<1, 1, 1, 2, true>(m, x, n_in, s);
        break;
    case 2048:
        type == 13 ? run45<1, 1, 2, true, 1, true>(m, x, n_in, s)
        : type == 12 ? run45<1, 1, 1, false, 1, true>(m, x, n_in, s) : run6<1, 1, 1, 1, true>(m, x, n_in, s);
        break;
    default:
        type == 13 ? run45<1, 2, 2, true, 1, true>(m, x, n_in, s)
        : type == 12 ? run45<1, 2, 1, false, 1, true>(m, x, n_in, s) : run6<1, 2, 2, 1, true>(m, x, n_in, s);
    }
}

// ncols columns, two a launch.  Rows in flight a warp (U) as measured best on the GTX 1050 per type, width and columns.
inline void run(int type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const bool wide = n_in == 4096;
    for (int c = 0; c < ncols; c += 2) {
        const int nc = std::min(2, ncols - c);
        const Q81Block* xc = x + std::size_t(c) * std::size_t(n_in / 32);
        float* yc = y + std::size_t(c) * std::size_t(n_out);
        const Mats m{w, w, yc, yc, n_out, n_out};
        if (n_in < 2048) {   // narrow rows, G a warp
            const bool four = n_in == 512;
            if (type == 13) {
                if (four) nc == 1 ? run45<1, 1, 2, true, 4>(m, xc, n_in, s) : run45<2, 1, 1, true, 4>(m, xc, n_in, s);
                else nc == 1 ? run45<1, 1, 2, true, 2>(m, xc, n_in, s) : run45<2, 1, 1, true, 2>(m, xc, n_in, s);
            } else if (type == 12) {
                if (four) nc == 1 ? run45<1, 1, 1, false, 4>(m, xc, n_in, s) : run45<2, 1, 1, false, 4>(m, xc, n_in, s);
                else nc == 1 ? run45<1, 1, 1, false, 2>(m, xc, n_in, s) : run45<2, 1, 1, false, 2>(m, xc, n_in, s);
            } else {
                if (four) nc == 1 ? run6<1, 1, 1, 4>(m, xc, n_in, s) : run6<2, 1, 1, 4>(m, xc, n_in, s);
                else nc == 1 ? run6<1, 1, 1, 2>(m, xc, n_in, s) : run6<2, 1, 1, 2>(m, xc, n_in, s);
            }
            continue;
        }
        if (type == 13) {
            if (!wide) nc == 1 ? run45<1, 1, 2, true>(m, xc, n_in, s) : run45<2, 1, 1, true>(m, xc, n_in, s);
            else nc == 1 ? run45<1, 2, 2, true>(m, xc, n_in, s) : run45<2, 2, 1, true>(m, xc, n_in, s);
        } else if (type == 12) {
            if (!wide) nc == 1 ? run45<1, 1, 1, false>(m, xc, n_in, s) : run45<2, 1, 1, false>(m, xc, n_in, s);
            else nc == 1 ? run45<1, 2, 1, false>(m, xc, n_in, s) : run45<2, 2, 1, false>(m, xc, n_in, s);
        } else {
            if (!wide) nc == 1 ? run6<1, 1, 1>(m, xc, n_in, s) : run6<2, 1, 2>(m, xc, n_in, s);
            else nc == 1 ? run6<1, 2, 2>(m, xc, n_in, s) : run6<2, 2, 1>(m, xc, n_in, s);
        }
    }
}

}  // namespace pmv
