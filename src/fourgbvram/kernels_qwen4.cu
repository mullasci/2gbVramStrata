// src/fourgbvram/kernels_qwen4.cu - Qwen4's kernels (kernels.hpp): its hyper-connections and its n-gram embedding
// layer (PLE).  The reference for every formula is llama.cpp's qwen4exp graph (src/models/qwen4exp.cpp): each kernel
// names the graph's function it stands for.  A token's residual is hc streams of n_embd values, stream after stream
// ([n_embd, hc, T] in ggml's order).
#include "strata/fourgbvram/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include <stdexcept>
#include <string>

namespace strata::fourgbvram {
namespace {

constexpr int WARP = 32;
constexpr int THREADS = 256;

cudaStream_t cs(void* s) { return (cudaStream_t) s; }
unsigned grid(size_t n, int b) { return (unsigned) ((n + (size_t) b - 1) / (size_t) b); }

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, WARP);
    return x;
}

// The sum of every thread's x, to every thread of the block.
__device__ float block_sum(float x) {
    __shared__ float part[WARP];
    x = warp_sum(x);
    const int lane = threadIdx.x & (WARP - 1), w = threadIdx.x / WARP;
    __syncthreads();   // the last call's readers of part[0] are through
    if (lane == 0) part[w] = x;
    __syncthreads();
    x = threadIdx.x < (blockDim.x + WARP - 1) / WARP ? part[threadIdx.x] : 0.f;
    if (w == 0) x = warp_sum(x);
    if (threadIdx.x == 0) part[0] = x;
    __syncthreads();
    return part[0];
}

// build_hc_mix's grouped RMSNorm: each stream normed over its own n_embd values, times the stream's gamma.  A block a
// stream (blockIdx.x) and token (blockIdx.y).
__global__ void hc_norm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                               int n_embd, int hc, float eps) {
    const size_t row = (size_t) blockIdx.y * hc + blockIdx.x;
    const float* xr = x + row * n_embd;
    float* yr = y + row * n_embd;
    const float* wr = w + (size_t) blockIdx.x * n_embd;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) ss += xr[i] * xr[i];
    const float scale = 1.f / sqrtf(block_sum(ss) / (float) n_embd + eps);
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) yr[i] = xr[i] * scale * wr[i];
}

// build_hc_mix's low-rank activation: silu(down / hc), from rows `stride` values apart (the down rows, then inject's).
__global__ void hc_lo_kernel(const float* __restrict__ di, float* __restrict__ lo, int lr, int stride, float inv_hc,
                             size_t count) {
    const size_t at = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= count) return;
    const size_t t = at / lr, j = at % lr;
    const float v = di[t * stride + j] * inv_hc;
    lo[at] = v * sigm(v);
}

// build_hc_mix's collapse: the streams gated by sigmoid(gate), then their mean.
__global__ void hc_mix_kernel(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ out,
                              int n_embd, int hc, float inv_hc, size_t count) {
    const size_t at = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= count) return;
    const size_t t = at / n_embd, i = at % n_embd;
    const size_t base = t * hc * n_embd + i;
    float m = xn[base] * sigm(gate[base]);
    for (int c = 1; c < hc; ++c) m += xn[base + (size_t) c * n_embd] * sigm(gate[base + (size_t) c * n_embd]);
    out[at] = m * inv_hc;
}

// build_hc_combine: every stream adds the block's output times 2 * sigmoid(inject / hc), its own weight.
__global__ void hc_combine_kernel(const float* __restrict__ x, const float* __restrict__ inj, int stride,
                                  float* __restrict__ r, int n_embd, int hc, float inv_hc, size_t count) {
    const size_t at = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= count) return;
    const size_t t = at / ((size_t) hc * n_embd), c = (at / n_embd) % hc, i = at % n_embd;
    const float w = 2.f * sigm(inj[t * stride + c] * inv_hc);
    r[at] += x[t * n_embd + i] * w;
}

// build_ple's gate: each stream's key and query RMS-normed with their weights, their dot product over sqrt(n_embd),
// and sigmoid(sign(s) * sqrt(max(|s|, 1e-6))).  A block a stream (blockIdx.x) and token (blockIdx.y).
__global__ void ple_gate_kernel(const float* __restrict__ key, const float* __restrict__ r,
                                const float* __restrict__ wk, const float* __restrict__ wq, float* __restrict__ g,
                                int n_embd, int hc, float eps) {
    const size_t row = (size_t) blockIdx.y * hc + blockIdx.x;
    const float* k = key + row * n_embd;
    const float* q = r + row * n_embd;
    const float* wkc = wk + (size_t) blockIdx.x * n_embd;
    const float* wqc = wq + (size_t) blockIdx.x * n_embd;
    float sk = 0.f, sq = 0.f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        sk += k[i] * k[i];
        sq += q[i] * q[i];
    }
    const float ik = 1.f / sqrtf(block_sum(sk) / (float) n_embd + eps);
    const float iq = 1.f / sqrtf(block_sum(sq) / (float) n_embd + eps);
    float d = 0.f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) d += (k[i] * ik * wkc[i]) * (q[i] * iq * wqc[i]);
    const float s = block_sum(d) * (1.f / sqrtf((float) n_embd));
    if (threadIdx.x == 0) {
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float sgn = s > 0.f ? 1.f : s < 0.f ? -1.f : 0.f;
        g[row] = sigm(sgn * mag);
    }
}

// build_ple's convolution input: the value broadcast across the streams times each stream's gate, RMS-normed a
// stream with its weights.  A block a stream (blockIdx.x) and token (blockIdx.y).
__global__ void ple_conv_in_kernel(const float* __restrict__ value, const float* __restrict__ g,
                                   const float* __restrict__ wc, float* __restrict__ x, int n_embd, int hc, float eps) {
    const size_t row = (size_t) blockIdx.y * hc + blockIdx.x;
    const float* v = value + (size_t) blockIdx.y * n_embd;
    const float gate = g[row];
    const float* w = wc + (size_t) blockIdx.x * n_embd;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float a = v[i] * gate;
        ss += a * a;
    }
    const float scale = 1.f / sqrtf(block_sum(ss) / (float) n_embd + eps);
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) x[row * n_embd + i] = v[i] * gate * scale * w[i];
}

// build_ple's depthwise causal convolution (dilated by the n-gram size) and its SiLU, added with the gated value to
// the residual; then the channel's last `hist` inputs become its history.  A thread a channel; its tokens in turn.
template <int H>
__global__ void ple_conv_kernel(const float* __restrict__ x, const float* __restrict__ value,
                                const float* __restrict__ g, const float* __restrict__ w, float* __restrict__ hist,
                                float* __restrict__ r, int n_embd, int hc, int kern, int dil, int rows,
                                float* __restrict__ snap, size_t snap_stride, unsigned bits) {
    const int channels = hc * n_embd;
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) return;
    float past[H];
#pragma unroll
    for (int j = 0; j < H; ++j) past[j] = hist[(size_t) ch * H + j];   // past[0]: H positions back, the oldest
    const auto in = [&](int t) { return t >= 0 ? x[(size_t) t * channels + ch] : past[H + t]; };
    const float* wch = w + (size_t) ch * kern;
    const int c = ch / n_embd, i = ch % n_embd;
    for (int t = 0; t < rows; ++t) {
        float y = 0.f;
        for (int k = 0; k < kern; ++k) y += in(t - (kern - 1 - k) * dil) * wch[k];   // tap k: (kern-1-k)*dil back
        const float conv = y * sigm(y);
        const float gated = value[(size_t) t * n_embd + i] * g[(size_t) t * hc + c];
        r[(size_t) t * channels + ch] += gated + conv;
        if (snap && (bits >> t & 1u)) {   // the history after token t
            float* s = snap + (size_t) __popc(bits & ((1u << t) - 1u)) * snap_stride + (size_t) ch * H;
            for (int j = 0; j < H; ++j) s[j] = in(t + 1 - H + j);
        }
    }
    float next[H];
#pragma unroll
    for (int j = 0; j < H; ++j) next[j] = in(rows - H + j);
#pragma unroll
    for (int j = 0; j < H; ++j) hist[(size_t) ch * H + j] = next[j];
}

// --- the sparse attention's indexer (build_qsa_top_k)

// A row of raw indexer keys into the cache (fp16, as llama.cpp's indexer cache): row t at position pos + t.
__global__ void qsa_store_kernel(const float* __restrict__ k, __half* __restrict__ cache, long long pos, int dim) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < dim; i += blockDim.x)
        cache[(size_t) (pos + t) * dim + i] = __float2half_rn(k[(size_t) t * dim + i]);
}

// A block's key before its norm and turn: the mean of its `ratio` positions' raw keys (their sum, then / ratio).
__global__ void qsa_pool_kernel(const __half* __restrict__ cache, float* __restrict__ out, int dim, int ratio) {
    const size_t b = blockIdx.x;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float s = __half2float(cache[(b * ratio) * dim + i]);
        for (int j = 1; j < ratio; ++j) s += __half2float(cache[(b * ratio + j) * dim + i]);
        out[b * dim + i] = s * (1.f / (float) ratio);
    }
}

// A query's score of a block: the sum over the indexer's heads of relu(q_h . k_b), for up to QSA_QUERIES queries in shared
// memory, QSA_BLOCKS blocks' keys a block of threads, a warp a key.  The key is read once, into registers, for all of them:
// with --kv-resident the keys are in pinned RAM (15 MB a layer at 120,000 positions) and every read crosses the bus.  Each
// score is the same sums in the same order whatever other queries it is computed with.
constexpr int QSA_BLOCKS = 8;
constexpr int QSA_QUERIES = 16;
template <int EACH>   // a key's values a lane
__global__ void qsa_score_kernel(const float* __restrict__ q, const float* __restrict__ kb, float* __restrict__ score,
                                 int heads, int rows, int nb, int score_stride) {
    extern __shared__ float qs[];
    constexpr int dim = EACH * WARP;
    for (int i = threadIdx.x; i < rows * heads * dim; i += blockDim.x) qs[i] = q[i];
    __syncthreads();
    const int w = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    const int b = blockIdx.x * QSA_BLOCKS + w;
    if (b >= nb) return;
    float k[EACH];
#pragma unroll
    for (int i = 0; i < EACH; ++i) k[i] = kb[(size_t) b * dim + i * WARP + lane];
    for (int t = 0; t < rows; ++t) {
        float total = 0.f;
        for (int h = 0; h < heads; ++h) {
            const float* qh = qs + (t * heads + h) * dim + lane;
            float d = 0.f;
#pragma unroll
            for (int i = 0; i < EACH; ++i) d += qh[i * WARP] * k[i];
            d = warp_sum(d);
            total += fmaxf(d, 0.f);
        }
        if (lane == 0) score[(size_t) t * score_stride + b] = total;
    }
}

// Inclusive prefix sum of v over the block (1024 threads at most); the block's total to *sum.
__device__ int block_scan(int v, int* sum) {
    __shared__ int warps[WARP];
    const int lane = threadIdx.x % WARP, w = threadIdx.x / WARP;
#pragma unroll
    for (int o = 1; o < WARP; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffff, v, o, WARP);
        if (lane >= o) v += y;
    }
    __syncthreads();
    if (lane == WARP - 1) warps[w] = v;
    __syncthreads();
    if (w == 0) {
        int x = lane < (int) (blockDim.x / WARP) ? warps[lane] : 0;
#pragma unroll
        for (int o = 1; o < WARP; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffff, x, o, WARP);
            if (lane >= o) x += y;
        }
        warps[lane] = x;
    }
    __syncthreads();
    if (w > 0) v += warps[w - 1];
    if (sum) *sum = warps[blockDim.x / WARP - 1];
    __syncthreads();
    return v;
}

// The count of a query's visible blocks whose score's bits are at least (or above) `bits` (scores are never
// negative, so their bits order as the scores do).
__device__ int qsa_count(const float* s, int nbv, unsigned bits, bool above) {
    int c = 0;
    for (int b = threadIdx.x; b < nbv; b += blockDim.x) {
        const unsigned x = __float_as_uint(s[b]);
        c += above ? x > bits : x >= bits;
    }
    int total;
    block_scan(c, &total);
    return total;
}

// A query's cells, ascending: the `budget` best-scored whole blocks before its own incomplete one (all of them where
// there are no more; on equal scores the earlier block), each block's `ratio` positions, then the incomplete block's
// positions up to the query's own.  A block a query.  The reference's set: indexer_top_k / ratio blocks and the tail.
__global__ void qsa_select_kernel(const float* __restrict__ score, int score_stride, long long pos, int budget,
                                  int ratio, int32_t* __restrict__ cells, int cells_stride, int* __restrict__ count) {
    const int t = blockIdx.x;
    const long long p = pos + t;
    const int nbv = (int) ((p + 1) / ratio);
    const float* s = score + (size_t) t * score_stride;
    int32_t* out = cells + (size_t) t * cells_stride;
    unsigned thr = 0;
    int need_eq = 0;   // of the blocks at the threshold, the earliest this many
    const bool all = nbv <= budget;
    if (!all) {
        unsigned lo = 0, hi = 0x7f800000u;   // the largest bits with at least `budget` blocks at or above them
        while (lo < hi) {
            const unsigned mid = lo + (hi - lo + 1) / 2;
            if (qsa_count(s, nbv, mid, false) >= budget) lo = mid;
            else hi = mid - 1;
        }
        thr = lo;
        need_eq = budget - qsa_count(s, nbv, thr, true);
    }
    int at = 0, eq_before = 0;
    for (int base = 0; base < nbv; base += blockDim.x) {
        const int b = base + threadIdx.x;
        const unsigned x = b < nbv ? __float_as_uint(s[b]) : 0u;
        const bool eq = !all && b < nbv && x == thr;
        int eq_total;
        const int eq_rank = block_scan(eq ? 1 : 0, &eq_total) - (eq ? 1 : 0) + eq_before;
        const bool take = b < nbv && (all || x > thr || (eq && eq_rank < need_eq));
        int taken;
        const int rank = block_scan(take ? 1 : 0, &taken) - (take ? 1 : 0) + at;
        if (take)
            for (int j = 0; j < ratio; ++j) out[rank * ratio + j] = b * ratio + j;
        at += taken;
        eq_before += eq_total;
    }
    for (int c = (int) (nbv * ratio) + threadIdx.x; c <= p; c += blockDim.x) out[at * ratio + (c - nbv * ratio)] = c;
    if (threadIdx.x == 0) count[t] = at * ratio + (int) (p + 1 - (long long) nbv * ratio);
}

// Rows of `bytes` bytes (a multiple of 4) from a cache, `pitch` bytes a row, into a compact copy: query g's cell j
// (cells[g * cells_stride + j]) to row g * dst_rows + j.  A block a cell and query (blockIdx.y).  With a ring
// (--kv-resident), a cell from hot_lo on is in the ring's slot cell % ring_rows, and one before it in the host copy
// of the whole context (pinned RAM, read over the bus), `pitch` bytes a row too.
__global__ void qsa_gather_kernel(const uint8_t* __restrict__ src, const uint8_t* __restrict__ host, size_t pitch,
                                  int bytes, int ring_rows, long long hot_lo,
                                  const int32_t* __restrict__ cells, int cells_stride, const int* __restrict__ count,
                                  uint8_t* __restrict__ dst, int dst_rows) {
    const int g = blockIdx.y, j = blockIdx.x;
    if (j >= count[g]) return;
    const long long cell = cells[(size_t) g * cells_stride + j];
    const uint8_t* base = src;
    size_t row = (size_t) cell;
    if (host && cell < hot_lo) base = host;
    else if (ring_rows > 0) row = (size_t) (cell % ring_rows);
    const uint32_t* a = (const uint32_t*) (base + row * pitch);
    uint32_t* d = (uint32_t*) (dst + ((size_t) g * dst_rows + j) * (size_t) bytes);
    for (int i = threadIdx.x; i < bytes / 4; i += blockDim.x) d[i] = a[i];
}

}  // namespace

void qsa_store(const float* k, void* cache, int64_t pos, int rows, int dim, void* stream) {
    if (rows <= 0) return;
    qsa_store_kernel<<<rows, 128, 0, cs(stream)>>>(k, (__half*) cache, (long long) pos, dim);
    ck("qsa_store");
}

void qsa_pool(const void* cache, float* out, int blocks, int dim, int ratio, void* stream) {
    if (blocks <= 0) return;
    qsa_pool_kernel<<<blocks, 128, 0, cs(stream)>>>((const __half*) cache, out, dim, ratio);
    ck("qsa_pool");
}

void qsa_score(const float* q, const float* kb, float* score, int heads, int dim, int rows, int blocks,
               int score_stride, void* stream) {
    if (rows <= 0 || blocks <= 0) return;
    const unsigned g = grid((size_t) blocks, QSA_BLOCKS);
    for (int t = 0; t < rows; t += QSA_QUERIES) {
        const int m = rows - t < QSA_QUERIES ? rows - t : QSA_QUERIES;
        const size_t shared = (size_t) m * heads * dim * sizeof(float);
        const float* qt = q + (size_t) t * heads * dim;
        float* st = score + (size_t) t * score_stride;
        const auto run = [&](auto kernel) {
            kernel<<<g, QSA_BLOCKS * WARP, shared, cs(stream)>>>(qt, kb, st, heads, m, blocks, score_stride);
        };
        if (dim == 128) run(qsa_score_kernel<4>);
        else if (dim == 64) run(qsa_score_kernel<2>);
        else if (dim == 256) run(qsa_score_kernel<8>);
        else throw std::invalid_argument("qsa_score: keys of 64, 128 or 256 values");
    }
    ck("qsa_score");
}

void qsa_select(const float* score, int score_stride, int64_t pos, int rows, int budget, int ratio, int32_t* cells,
                int cells_stride, int* count, void* stream) {
    if (rows <= 0) return;
    qsa_select_kernel<<<rows, 1024, 0, cs(stream)>>>(score, score_stride, (long long) pos, budget, ratio, cells,
                                                    cells_stride, count);
    ck("qsa_select");
}

void qsa_gather(const void* src, size_t pitch, int bytes, const int32_t* cells, int cells_stride, const int* count,
                int rows, int max_cells, void* dst, int dst_rows, void* stream) {
    if (rows <= 0 || max_cells <= 0) return;
    if (bytes % 4 || pitch % 4) throw std::invalid_argument("qsa_gather: rows of whole 4-byte words");
    qsa_gather_kernel<<<dim3((unsigned) max_cells, (unsigned) rows), 128, 0, cs(stream)>>>(
        (const uint8_t*) src, nullptr, pitch, bytes, 0, 0, cells, cells_stride, count, (uint8_t*) dst, dst_rows);
    ck("qsa_gather");
}

void qsa_gather_ring(const void* ring, int ring_rows, const void* host, int64_t hot_lo, size_t pitch, int bytes,
                     const int32_t* cells, int cells_stride, const int* count, int rows, int max_cells, void* dst,
                     int dst_rows, void* stream) {
    if (rows <= 0 || max_cells <= 0) return;
    if (bytes % 4 || pitch % 4) throw std::invalid_argument("qsa_gather_ring: rows of whole 4-byte words");
    if (ring_rows <= 0 || !host) throw std::invalid_argument("qsa_gather_ring: a ring and its host copy");
    qsa_gather_kernel<<<dim3((unsigned) max_cells, (unsigned) rows), 128, 0, cs(stream)>>>(
        (const uint8_t*) ring, (const uint8_t*) host, pitch, bytes, ring_rows, (long long) hot_lo, cells, cells_stride,
        count, (uint8_t*) dst, dst_rows);
    ck("qsa_gather_ring");
}

void hc_norm(const float* x, const float* w, float* y, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    hc_norm_kernel<<<dim3((unsigned) hc, (unsigned) rows), THREADS, 0, cs(stream)>>>(x, w, y, n_embd, hc, eps);
    ck("hc_norm");
}

void hc_lo(const float* di, float* lo, int lr, int stride, float inv_hc, int rows, void* stream) {
    const size_t count = (size_t) rows * lr;
    if (!count) return;
    hc_lo_kernel<<<grid(count, THREADS), THREADS, 0, cs(stream)>>>(di, lo, lr, stride, inv_hc, count);
    ck("hc_lo");
}

void hc_mix(const float* xn, const float* gate, float* out, int n_embd, int hc, int rows, void* stream) {
    const size_t count = (size_t) rows * n_embd;
    if (!count) return;
    hc_mix_kernel<<<grid(count, THREADS), THREADS, 0, cs(stream)>>>(xn, gate, out, n_embd, hc, 1.f / (float) hc,
                                                                     count);
    ck("hc_mix");
}

void hc_combine(const float* x, const float* inj, int stride, float* r, int n_embd, int hc, int rows, void* stream) {
    const size_t count = (size_t) rows * hc * n_embd;
    if (!count) return;
    hc_combine_kernel<<<grid(count, THREADS), THREADS, 0, cs(stream)>>>(x, inj, stride, r, n_embd, hc,
                                                                         1.f / (float) hc, count);
    ck("hc_combine");
}

void ple_gate(const float* key, const float* r, const float* wk, const float* wq, float* g, int n_embd, int hc,
              int rows, float eps, void* stream) {
    if (rows <= 0) return;
    ple_gate_kernel<<<dim3((unsigned) hc, (unsigned) rows), THREADS, 0, cs(stream)>>>(key, r, wk, wq, g, n_embd, hc,
                                                                                     eps);
    ck("ple_gate");
}

void ple_conv_in(const float* value, const float* g, const float* wc, float* x, int n_embd, int hc, int rows,
                 float eps, void* stream) {
    if (rows <= 0) return;
    ple_conv_in_kernel<<<dim3((unsigned) hc, (unsigned) rows), THREADS, 0, cs(stream)>>>(value, g, wc, x, n_embd, hc,
                                                                                        eps);
    ck("ple_conv_in");
}

void ple_conv(const float* x, const float* value, const float* g, const float* w, float* hist, float* r, int n_embd,
              int hc, int kern, int dil, int rows, void* stream, float* snap, size_t snap_stride, unsigned bits) {
    if (rows <= 0) return;
    const int hist_rows = (kern - 1) * dil;
    const unsigned blocks = grid((size_t) hc * n_embd, THREADS);
    switch (hist_rows) {
    case 9:
        ple_conv_kernel<9><<<blocks, THREADS, 0, cs(stream)>>>(x, value, g, w, hist, r, n_embd, hc, kern, dil, rows,
                                                               snap, snap_stride, bits);
        break;
    default:
        throw std::invalid_argument("ple_conv: a history of " + std::to_string(hist_rows) +
                                    " rows ((kernel - 1) * n-gram size); this build takes 9");
    }
    ck("ple_conv");
}

}  // namespace strata::fourgbvram
