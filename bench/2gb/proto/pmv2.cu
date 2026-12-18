// pmv.cu - prototype: a warp-a-row K-quant matrix-vector product for Pascal (GTX 1050), against the llama.cpp-shaped
// native kernel (one row a block of 4 warps).  Q5_K, Q4_K, Q6_K; one or two columns.  Checks each against a double
// reference on the host and times each over copies of the weights larger than L2.
//   nvcc -O3 -arch=sm_61 -o pmv pmv.cu && ./pmv
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)

struct Q81 { half2 ds; int8_t qs[32]; };          // 36 bytes
struct Q5K { half2 dm; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };   // 176
struct Q4K { half2 dm; uint8_t scales[12]; uint8_t qs[128]; };                   // 144
struct Q6K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; half d; };      // 210

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ---------------------------------------------------------------- the native (llama.cpp-shaped) Q5_K kernel, copied
__device__ __forceinline__ float q5_q8_dot(const Q5K* __restrict__ bq5, const Q81* __restrict__ bq8, int iqs) {
    int vl[2], vh[2], u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0]; vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset; vh[1] = qh[4] >> bq8_offset;
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
    const int j = bq8_offset / 2, jm = j & 1;
    const uint32_t s0 = scales[jm], s2 = scales[jm + 2], s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
    for (int i = 0; i < 2; ++i) {
        const Q81* b = bq8 + bq8_offset + i;
        d8[i] = __low2float(b->ds);
        const int* q8 = reinterpret_cast<const int*>(b->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0]; u[2 * i + 1] = q8[4];
    }
    float sumf_d = 0.f, sumf_m = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0 = ((vl[0] >> (4 * i)) & 0x0f0f0f0f) | (((vh[0] >> i) << 4) & 0x10101010);
        const int v1 = ((vl[1] >> (4 * i)) & 0x0f0f0f0f) | (((vh[1] >> i) << 4) & 0x10101010);
        const int dot1 = __dp4a(v0, u[2 * i], __dp4a(v1, u[2 * i + 1], 0));
        const int dot2 = __dp4a(0x01010101, u[2 * i], __dp4a(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm = __half22float2(bq5->dm);
    return dm.x * sumf_d - dm.y * sumf_m;
}
__launch_bounds__(128, 1)
__global__ void native_q5k(const Q5K* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int row = blockIdx.x;
    const int bpr = n_in / 256;
    float tmp = 0.f;
    for (int kbx = tid / 16; kbx < bpr; kbx += 8) {
        const int kqs = 2 * (tid % 16);
        tmp += q5_q8_dot(w + size_t(row) * bpr + kbx, x + kbx * 8, kqs);
    }
    __shared__ float part[3][32];
    if (threadIdx.y > 0) part[threadIdx.y - 1][threadIdx.x] = tmp;
    __syncthreads();
    if (threadIdx.y > 0) return;
    for (int l = 0; l < 3; ++l) tmp += part[l][threadIdx.x];
    tmp = warp_sum(tmp);
    if (threadIdx.x == 0) y[row] = tmp;
}

// ---------------------------------------------------------------- the warp-a-row kernels
// A lane takes, of every super-block it covers, one quarter: lane & 3 = p.  The activation's slices a lane needs are
// read once into registers (with their scales and the exact integer sums of their q8 values) and serve every row the
// warp computes.  Super-blocks per lane: SB = n_in / 2048 (n_in = 2048 * SB).
template<int NC, int SB>
struct XSlice {
    int v[NC][SB][16];   // 64 activation values: two 32-value q8_1 blocks
    float d[NC][SB][2];  // their scales
    float s[NC][SB][2];  // scale * exact integer sum
};
template<int NC, int SB>
__device__ __forceinline__ void load_x(XSlice<NC, SB>& xs, const Q81* __restrict__ x, int n_in, int lane, int group) {
    // group = the 64-value group of the super-block a lane takes: Q5_K / Q4_K: values [64p, 64p + 64), blocks 2p, 2p+1
    const int p = lane & 3;
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int s = 0; s < SB; ++s) {
            const int sb = (lane >> 2) + 8 * s;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const Q81* b = x + size_t(c) * (n_in / 32) + sb * 8 + 2 * p + h;
                const int* q = reinterpret_cast<const int*>(b->qs);
                int sum = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int u = __ldg(q + i);
                    xs.v[c][s][8 * h + i] = u;
                    sum = __dp4a(0x01010101, u, sum);
                }
                const float d = __low2float(b->ds);
                xs.d[c][s][h] = d;
                xs.s[c][s][h] = d * float(sum);
            }
        }
    (void) group;
}
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
__device__ __forceinline__ uint4 ldg4(const void* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }

// Q6_K: lane p of a super-block takes half n = p >> 1 (values [128n, 128n + 128)) and l in [16 (p & 1), +16): the
// values 128n + l + {0, 32, 64, 96}, sub-blocks of 16 with their own int8 scale.  The blocks are 210 bytes, so only
// 2-byte aligned: each 16-byte piece is read as five aligned words and shifted into place.
__device__ __forceinline__ void ld16_a2(const uint8_t* p, int out[4]) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* base = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
    const int sh = int(a & 3) * 8;
    uint32_t w[5];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = __ldg(base + i);
    w[4] = sh ? __ldg(base + 4) : 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = (int) __funnelshift_r(w[i], w[i + 1], sh);
}
template<int NC, int SB>
struct XSlice6 {
    int v[NC][SB][16];   // the 64 values a lane takes: 4 runs of 16 (l + 0, 32, 64, 96)
    float d[NC][SB][4];  // each run's q8_1 scale (a run is half a q8_1 block)
};
template<int NC, int SB>
__device__ __forceinline__ void load_x6(XSlice6<NC, SB>& xs, const Q81* __restrict__ x, int n_in, int lane) {
    const int p = lane & 3, n = p >> 1, l0 = 16 * (p & 1);
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int s = 0; s < SB; ++s) {
            const int sb = (lane >> 2) + 8 * s;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int v0 = 256 * sb + 128 * n + 32 * k + l0;   // first of 16 values
                const Q81* b = x + size_t(c) * (n_in / 32) + v0 / 32;
                const int* q = reinterpret_cast<const int*>(b->qs) + (v0 % 32) / 4;
#pragma unroll
                for (int i = 0; i < 4; ++i) xs.v[c][s][4 * k + i] = __ldg(q + i);
                xs.d[c][s][k] = __low2float(b->ds);
            }
        }
}

// ---------------------------------------------------------------- persistent warp-a-row kernels, U rows in flight
// Every warp of the grid keeps its activation slices in registers and walks the rows warp, warp + nw, ...; the grid is
// as many blocks as the card holds at once.  U rows' weights are loaded before any is computed.
// Q4_K / Q5_K scales and mins of the pair p (sub-blocks 2p and 2p + 1), branch-free (the words are the 12 bytes).
__device__ __forceinline__ void pair_scales(const uint4& hd, int p, int& sa, int& ma, int& sb, int& mb) {
    const uint32_t s0 = hd.y, s1 = hd.z, s2 = hd.w;
    const uint32_t lo_s = s0 & 0x3f3f3f3fu, lo_m = s1 & 0x3f3f3f3fu;
    const uint32_t hi_s = (s2 & 0x0f0f0f0fu) | ((s0 & 0xc0c0c0c0u) >> 2);
    const uint32_t hi_m = ((s2 >> 4) & 0x0f0f0f0fu) | ((s1 & 0xc0c0c0c0u) >> 2);
    const uint32_t ws = p < 2 ? lo_s : hi_s, wm = p < 2 ? lo_m : hi_m;
    const int k = 16 * (p & 1);
    sa = (ws >> k) & 0xff; sb = (ws >> (k + 8)) & 0xff;
    ma = (wm >> k) & 0xff; mb = (wm >> (k + 8)) & 0xff;
}

template<int NC, int SB, int U, bool Q5>
__launch_bounds__(128)
__global__ void pq45k(const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    constexpr int BS = Q5 ? 176 : 144;
    constexpr int NL = Q5 ? 5 : 3;   // uint4 loads a lane a super-block
    const int lane = threadIdx.x, p = lane & 3;
    const int warp = blockIdx.x * 4 + threadIdx.y, nw = gridDim.x * 4;
    XSlice<NC, SB> xs;
    load_x<NC, SB>(xs, x, n_in, lane, 0);
    const size_t row_bytes = size_t(n_in / 256) * BS;
#pragma unroll 1
    for (int r0 = warp; r0 < n_out; r0 += nw * U) {
        uint4 raw[U][SB][NL];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int row = min(r0 + u * nw, n_out - 1);
#pragma unroll
            for (int s = 0; s < SB; ++s) {
                const uint8_t* blk = w + row * row_bytes + size_t((lane >> 2) + 8 * s) * BS;
                raw[u][s][0] = ldg4(blk);
                if (Q5) {
                    raw[u][s][1] = ldg4(blk + 16); raw[u][s][2] = ldg4(blk + 32);
                    raw[u][s][3] = ldg4(blk + 48 + 32 * p); raw[u][s][4] = ldg4(blk + 64 + 32 * p);
                } else {
                    raw[u][s][1] = ldg4(blk + 16 + 32 * p); raw[u][s][2] = ldg4(blk + 32 + 32 * p);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            float acc[NC] = {};
#pragma unroll
            for (int s = 0; s < SB; ++s) {
                const uint4& hd = raw[u][s][0];
                int sa, ma, sbb, mb;
                pair_scales(hd, p, sa, ma, sbb, mb);
                const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&hd.x));
                const uint4& l0 = raw[u][s][Q5 ? 3 : 1];
                const uint4& l1 = raw[u][s][Q5 ? 4 : 2];
                const int ql[8] = {(int) l0.x, (int) l0.y, (int) l0.z, (int) l0.w, (int) l1.x, (int) l1.y, (int) l1.z, (int) l1.w};
                int qh[8] = {};
                if (Q5) {
                    const uint4& h0 = raw[u][s][1];
                    const uint4& h1 = raw[u][s][2];
                    const int t[8] = {(int) h0.x, (int) h0.y, (int) h0.z, (int) h0.w, (int) h1.x, (int) h1.y, (int) h1.z, (int) h1.w};
#pragma unroll
                    for (int i = 0; i < 8; ++i) qh[i] = t[i] >> (2 * p);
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
                        da = __dp4a(va, xs.v[c][s][i], da);
                        db = __dp4a(vb, xs.v[c][s][8 + i], db);
                    }
                    acc[c] += dm.x * (xs.d[c][s][0] * float(da * sa) + xs.d[c][s][1] * float(db * sbb)) -
                              dm.y * (xs.s[c][s][0] * float(ma) + xs.s[c][s][1] * float(mb));
                }
            }
            const int row = r0 + u * nw;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = warp_sum(acc[c]);
                if (lane == 0 && row < n_out) y[size_t(c) * n_out + row] = v;
            }
        }
    }
}

template<int NC, int SB, int U>
__launch_bounds__(128)
__global__ void pq6k(const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x, p = lane & 3, n = p >> 1, half16 = p & 1;
    const int warp = blockIdx.x * 4 + threadIdx.y, nw = gridDim.x * 4;
    XSlice6<NC, SB> xs;
    load_x6<NC, SB>(xs, x, n_in, lane);
    const size_t row_bytes = size_t(n_in / 256) * 210;
#pragma unroll 1
    for (int r0 = warp; r0 < n_out; r0 += nw * U) {
        int qa[U][SB][4], qb[U][SB][4], qh[U][SB][4], scw[U][SB];
        float dd[U][SB];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int row = min(r0 + u * nw, n_out - 1);
#pragma unroll
            for (int s = 0; s < SB; ++s) {
                const uint8_t* blk = w + row * row_bytes + size_t((lane >> 2) + 8 * s) * 210;
                ld16_a2(blk + 64 * n + 16 * half16, qa[u][s]);
                ld16_a2(blk + 64 * n + 32 + 16 * half16, qb[u][s]);
                ld16_a2(blk + 128 + 32 * n + 16 * half16, qh[u][s]);
                // the scales 192 + 8n + half16 + {0, 2, 4, 6} and d at 208: the aligned words around them
                const uintptr_t a = reinterpret_cast<uintptr_t>(blk + 192);
                const uint32_t* b4 = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
                const int sh = int(a & 3) * 8;
                const uint32_t w0 = __ldg(b4), w1 = __ldg(b4 + 1), w2 = __ldg(b4 + 2), w3 = __ldg(b4 + 3),
                               w4 = sh ? __ldg(b4 + 4) : 0u;   // past the block only when it is not needed
                const uint32_t s0 = __funnelshift_r(w0, w1, sh), s1 = __funnelshift_r(w1, w2, sh),
                               s2 = __funnelshift_r(w2, w3, sh), s3 = __funnelshift_r(w3, w4, sh);
                // bytes 8n + half16 + {0,2,4,6} of the 16: words (2n, 2n + 1), bytes half16, half16 + 2
                const uint32_t lo = n ? s2 : s0, hi = n ? s3 : s1;
                scw[u][s] = (int) __byte_perm(lo, hi, half16 ? 0x7531 : 0x6420);
                dd[u][s] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(blk + 208))));
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            float acc[NC] = {};
#pragma unroll
            for (int s = 0; s < SB; ++s) {
                const int sc0 = (int8_t) (scw[u][s] & 0xff), sc2 = (int8_t) ((scw[u][s] >> 8) & 0xff),
                          sc4 = (int8_t) ((scw[u][s] >> 16) & 0xff), sc6 = (int8_t) ((scw[u][s] >> 24) & 0xff);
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
                        d0 = __dp4a(v0, xs.v[c][s][i], d0);
                        d1 = __dp4a(v1, xs.v[c][s][4 + i], d1);
                        d2 = __dp4a(v2, xs.v[c][s][8 + i], d2);
                        d3 = __dp4a(v3, xs.v[c][s][12 + i], d3);
                    }
                    acc[c] += dd[u][s] * (xs.d[c][s][0] * float(d0 * sc0) + xs.d[c][s][1] * float(d1 * sc2) +
                                          xs.d[c][s][2] * float(d2 * sc4) + xs.d[c][s][3] * float(d3 * sc6));
                }
            }
            const int row = r0 + u * nw;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = warp_sum(acc[c]);
                if (lane == 0 && row < n_out) y[size_t(c) * n_out + row] = v;
            }
        }
    }
}

__global__ void read_bw(const uint4* __restrict__ p, size_t n, unsigned* out) {
    uint32_t a = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const uint4 v = __ldg(p + i);
        a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (a == 0x12345678u) *out = a;
}

// ---------------------------------------------------------------- host reference
static float h2f(uint16_t h) { __half x; memcpy(&x, &h, 2); return __half2float(x); }
static uint16_t sane_half(std::mt19937& g, int lo = 5) {
    const uint32_t r = g();
    return (uint16_t) (((r >> 31) << 15) | ((uint32_t(lo) + (r >> 10) % 4u) << 10) | (r & 0x3ffu));
}
static void h_scale_min(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
static void deq_row(int type, const uint8_t* row, int n_in, std::vector<double>& out) {
    out.assign(n_in, 0.0);
    for (int b = 0; b < n_in / 256; ++b) {
        double* y = out.data() + 256 * b;
        if (type == 13 || type == 12) {
            const int bs = type == 13 ? 176 : 144;
            const uint8_t* blk = row + size_t(b) * bs;
            uint16_t dh, mh; memcpy(&dh, blk, 2); memcpy(&mh, blk + 2, 2);
            const double d = h2f(dh), dmin = h2f(mh);
            const uint8_t* sc = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* ql = blk + (type == 13 ? 48 : 16);
            for (int j = 0; j < 4; ++j) {
                int s1, m1, s2, m2;
                h_scale_min(2 * j, sc, s1, m1);
                h_scale_min(2 * j + 1, sc, s2, m2);
                for (int l = 0; l < 32; ++l) {
                    int lo = ql[32 * j + l] & 0xF, hi = ql[32 * j + l] >> 4;
                    if (type == 13) { lo += (qh[l] >> (2 * j) & 1) << 4; hi += (qh[l] >> (2 * j + 1) & 1) << 4; }
                    y[64 * j + l] = d * s1 * lo - dmin * m1;
                    y[64 * j + 32 + l] = d * s2 * hi - dmin * m2;
                }
            }
        } else {   // Q6_K
            const uint8_t* blk = row + size_t(b) * 210;
            const uint8_t* ql = blk; const uint8_t* qh = blk + 128; const int8_t* sc = (const int8_t*) (blk + 192);
            uint16_t dh; memcpy(&dh, blk + 208, 2);
            const double d = h2f(dh);
            for (int n = 0; n < 2; ++n)
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const uint8_t* L = ql + 64 * n; const uint8_t* H = qh + 32 * n; const int8_t* S = sc + 8 * n;
                    const int q1 = ((L[l] & 0xF) | (((H[l] >> 0) & 3) << 4)) - 32;
                    const int q2 = ((L[l + 32] & 0xF) | (((H[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = ((L[l] >> 4) | (((H[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = ((L[l + 32] >> 4) | (((H[l] >> 6) & 3) << 4)) - 32;
                    y[128 * n + l] = d * S[is] * q1;
                    y[128 * n + l + 32] = d * S[is + 2] * q2;
                    y[128 * n + l + 64] = d * S[is + 4] * q3;
                    y[128 * n + l + 96] = d * S[is + 6] * q4;
                }
        }
    }
}

struct Shape { int type; int n_in, n_out; const char* name; };


int main(int argc, char** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 200;
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    printf("%s, %d SMs, L2 %d KiB\n", prop.name, prop.multiProcessorCount, prop.l2CacheSize / 1024);
    std::mt19937 g(1234);
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const Shape shapes[] = {
        {13, 2048, 8192, "Q5_K attn_qkv 2048x8192"}, {13, 2048, 4096, "Q5_K gate 2048x4096"},
        {13, 4096, 2048, "Q5_K attn_out 4096x2048"}, {13, 2048, 512, "Q5_K shexp 2048x512"},
        {14, 4096, 2048, "Q6_K ssm_out 4096x2048"}, {14, 2048, 8192, "Q6_K 2048x8192"},
        {12, 2048, 131072, "Q4_K draft head 2048x131072"}, {12, 2048, 248320, "Q4_K head 2048x248320"},
    };
    for (const Shape& sh : shapes) {
        const int bs = sh.type == 13 ? 176 : sh.type == 12 ? 144 : 210;
        const size_t row_bytes = size_t(sh.n_in / 256) * bs, wbytes = row_bytes * sh.n_out;
        const int copies = (int) std::max<size_t>(1, std::min<size_t>(16, (size_t(96) << 20) / wbytes));
        std::vector<uint8_t> hw(wbytes);
        for (auto& b : hw) b = (uint8_t) g();
        for (int r = 0; r < sh.n_out; ++r)
            for (int b = 0; b < sh.n_in / 256; ++b) {
                uint8_t* blk = hw.data() + r * row_bytes + size_t(b) * bs;
                uint16_t h1 = sane_half(g, 3), h2 = sane_half(g, 3);
                if (sh.type == 14) memcpy(blk + 208, &h1, 2);
                else { memcpy(blk, &h1, 2); memcpy(blk + 2, &h2, 2); }
            }
        const int nb = sh.n_in / 32;
        std::vector<Q81> hx(2 * nb);
        std::vector<double> xf(2 * sh.n_in);
        for (int c = 0; c < 2; ++c)
            for (int b = 0; b < nb; ++b) {
                const float d = 0.01f + 0.001f * (g() % 100);
                int sum = 0;
                for (int i = 0; i < 32; ++i) { const int8_t q = (int8_t) (int(g() % 255) - 127); hx[c * nb + b].qs[i] = q; sum += q; }
                const __half dh = __float2half(d);
                hx[c * nb + b].ds = __halves2half2(dh, __float2half(d * sum));
                for (int i = 0; i < 32; ++i) xf[c * sh.n_in + 32 * b + i] = double(__half2float(dh)) * hx[c * nb + b].qs[i];
            }
        uint8_t* dw; Q81* dx; float* dy;
        CK(cudaMalloc(&dw, wbytes * copies)); CK(cudaMalloc(&dx, hx.size() * sizeof(Q81))); CK(cudaMalloc(&dy, 2 * sh.n_out * 4));
        for (int k = 0; k < copies; ++k) CK(cudaMemcpy(dw + k * wbytes, hw.data(), wbytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(Q81), cudaMemcpyHostToDevice));
        std::vector<int> sample;
        for (int i = 0; i < 64; ++i) sample.push_back((int) ((size_t(i) * 2654435761u) % sh.n_out));
        sample.push_back(sh.n_out - 1);
        std::vector<double> ref(2 * sample.size());
        std::vector<double> row;
        for (size_t i = 0; i < sample.size(); ++i) {
            deq_row(sh.type, hw.data() + sample[i] * row_bytes, sh.n_in, row);
            for (int c = 0; c < 2; ++c) {
                double a = 0; for (int k = 0; k < sh.n_in; ++k) a += row[k] * xf[c * sh.n_in + k];
                ref[2 * i + c] = a;
            }
        }
        std::vector<float> hy(2 * sh.n_out);
        auto check = [&](int nc) {
            CK(cudaMemcpy(hy.data(), dy, nc * sh.n_out * 4, cudaMemcpyDeviceToHost));
            double worst = 0, scale = 0;
            for (size_t i = 0; i < sample.size(); ++i)
                for (int c = 0; c < nc; ++c) {
                    worst = std::max(worst, std::fabs(hy[c * sh.n_out + sample[i]] - ref[2 * i + c]));
                    scale = std::max(scale, std::fabs(ref[2 * i + c]));
                }
            return worst / (scale > 0 ? scale : 1);
        };
        auto timeit = [&](auto&& launch) {
            for (int k = 0; k < 5; ++k) launch(dw + (k % copies) * wbytes);
            CK(cudaEventRecord(e0));
            for (int k = 0; k < iters; ++k) launch(dw + (k % copies) * wbytes);
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaGetLastError());
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
            return 1000.0 * ms / iters;
        };
        printf("\n%s (%.2f MB, %d copies)\n", sh.name, wbytes / 1e6, copies);
        auto report = [&](const char* what, double us, double err, int nc) {
            printf("  %-34s %8.1f us  %6.1f GB/s  rel err %.1e%s\n", what, us, wbytes / (us * 1e3), err, nc == 2 ? "  (2 columns)" : "");
        };
        if (sh.type == 13) {
            double us = timeit([&](const uint8_t* w) { native_q5k<<<sh.n_out, dim3(32, 4)>>>((const Q5K*) w, dx, dy, sh.n_in, sh.n_out); });
            native_q5k<<<sh.n_out, dim3(32, 4)>>>((const Q5K*) dw, dx, dy, sh.n_in, sh.n_out);
            report("native (llama.cpp shape)", us, check(1), 1);
        }
        // the grid: as many blocks as the card holds at once, times M; never more than a warp a row
        auto run = [&](auto kernel, const char* nm, int nc, int U, int M) {
            int per_sm = 0;
            CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, 128, 0));
            cudaFuncAttributes fa; CK(cudaFuncGetAttributes(&fa, kernel));
            const int blocks = std::max(1, std::min(per_sm * prop.multiProcessorCount * M, (sh.n_out + 3) / 4));
            double us = timeit([&](const uint8_t* w) { kernel<<<blocks, dim3(32, 4)>>>(w, dx, dy, sh.n_in, sh.n_out); });
            CK(cudaMemset(dy, 0xff, 2 * sh.n_out * 4));
            kernel<<<blocks, dim3(32, 4)>>>(dw, dx, dy, sh.n_in, sh.n_out);
            char s[96]; snprintf(s, sizeof s, "%s U=%d M=%d (%d regs, %d/SM)", nm, U, M, fa.numRegs, per_sm);
            report(s, us, check(nc), nc);
        };
#define PRUN(K, NC, SBV, UV) for (int M : {1, 2}) run(K<NC, SBV, UV>, #K, NC, UV, M);
#define PRUN45(Q5, NC, SBV, UV) for (int M : {1, 2}) run(pq45k<NC, SBV, UV, Q5>, Q5 ? "pq5k" : "pq4k", NC, UV, M);
        if (sh.type == 13 && sh.n_in == 2048) { PRUN45(true, 1, 1, 1) PRUN45(true, 1, 1, 2) PRUN45(true, 1, 1, 3) PRUN45(true, 2, 1, 1) PRUN45(true, 2, 1, 2) }
        if (sh.type == 13 && sh.n_in == 4096) { PRUN45(true, 1, 2, 1) PRUN45(true, 1, 2, 2) PRUN45(true, 2, 2, 1) PRUN45(true, 2, 2, 2) }
        if (sh.type == 12 && sh.n_in == 2048) { PRUN45(false, 1, 1, 1) PRUN45(false, 1, 1, 2) PRUN45(false, 1, 1, 3) PRUN45(false, 2, 1, 1) PRUN45(false, 2, 1, 2) }
        if (sh.type == 14 && sh.n_in == 4096) { PRUN(pq6k, 1, 2, 1) PRUN(pq6k, 1, 2, 2) PRUN(pq6k, 2, 2, 1) PRUN(pq6k, 2, 2, 2) }
        if (sh.type == 14 && sh.n_in == 2048) { PRUN(pq6k, 1, 1, 1) PRUN(pq6k, 1, 1, 2) PRUN(pq6k, 1, 1, 3) PRUN(pq6k, 2, 1, 1) PRUN(pq6k, 2, 1, 2) }
        CK(cudaFree(dw)); CK(cudaFree(dx)); CK(cudaFree(dy));
    }
    return 0;
}
