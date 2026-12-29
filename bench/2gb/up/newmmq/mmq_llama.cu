// src/fourgbvram/mmq_llama.cu - Mmq (mmq.hpp) with the prompt kernels of a newer llama.cpp than the engines' pin: its checkout is given as
// -DSTRATA_MMQ_LLAMA_DIR, for these kernels alone.  CUDA only, without MXFP4 and NVFP4.  Against mmq.cu:
//  - it sums the rounded inputs itself (llama.cpp #31247);
//  - a launch over several matrices takes a list of tiles (matrix, first row, end), so that a matrix gets the tiles its own rows fill, where
//    the pinned version's launch has as many for each as the busiest one needs (#31047);
//  - the tiles' width comes from the average matrix (llama.cpp's rule; STRATA_MMQ_WIDTH=max: from the busiest).
#include "mmq.hpp"

#include "common.cuh"
#include "common-context.cuh"
#include "graph.cuh"
#include "internal-ops.cuh"
#include "mmid.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "strata/core/emulate.hpp"

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

[[noreturn]] void ggml_cuda_error(const char* stmt, const char* func, const char* file, int line, const char* msg) {
    std::fprintf(stderr, "ggml-cuda (strata mmq): %s: %s\n  in %s at %s:%d\n", msg, stmt, func, file, line);
    std::abort();
}

int ggml_cuda_get_device() {
    int id = 0;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

void ggml_cuda_set_device(int id) {
    if (id != ggml_cuda_get_device()) CUDA_CHECK(cudaSetDevice(id));
}

const ggml_cuda_device_info& ggml_cuda_info() {
    static ggml_cuda_device_info info = [] {
        ggml_cuda_device_info in = {};
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess) n = 0;
        in.device_count = in.physical_device_count = std::min(n, GGML_CUDA_MAX_DEVICES);
        for (int id = 0; id < in.device_count; ++id) {
            auto& d = in.devices[id];
            const auto attr = [id](cudaDeviceAttr a) {
                int v = 0;
                CUDA_CHECK(cudaDeviceGetAttribute(&v, a, id));
                return v;
            };
            d.cc = 100 * strata::cc_major_of(attr(cudaDevAttrComputeCapabilityMajor)) +
                   10 * strata::cc_minor_of(attr(cudaDevAttrComputeCapabilityMinor));
            d.smpbo = strata::smem_optin_of(attr(cudaDevAttrMaxSharedMemoryPerBlockOptin));
            d.nsm = attr(cudaDevAttrMultiProcessorCount);
            d.smpb = (size_t) attr(cudaDevAttrMaxSharedMemoryPerBlock);
            d.warp_size = attr(cudaDevAttrWarpSize);
            d.physical_device = id;
            d.physical_share_count = 1;
        }
        return in;
    }();
    return info;
}

namespace {
// Buffers are kept and reused, as in ggml_cuda_host.cu (stream-k's sums; none on Pascal)
struct CachingPool : ggml_cuda_pool {
    struct Buf { void* p; size_t size; bool used; };
    std::vector<Buf> bufs;
    std::mutex mu;
    void* alloc(size_t size, size_t* actual) override {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& b : bufs)
            if (!b.used && b.size >= size) { b.used = true; *actual = b.size; return b.p; }
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, size));
        bufs.push_back({p, size, true});
        *actual = size;
        return p;
    }
    void free(void* ptr, size_t) override {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& b : bufs)
            if (b.p == ptr) b.used = false;
    }
    ~CachingPool() override {
        for (auto& b : bufs) cudaFree(b.p);
    }
};

// The launches' lists of tiles, in pinned RAM that the kernels read where it is: 16 bytes a tile, which computes for a hundred
// microseconds.  A ring: before it comes round to tiles of launches that may still run, the stream is waited for.
struct TileRing {
    static constexpr size_t kSize = 1u << 18;
    ggml_cuda_mm_id_tile_spec* host = nullptr;
    size_t at = 0;
    ~TileRing() { if (host) cudaFreeHost(host); }
    ggml_cuda_mm_id_tile_spec* take(size_t n, cudaStream_t s) {
        if (n > kSize) throw std::runtime_error("mmq: too many tiles in a launch");
        if (!host) CUDA_CHECK(cudaMallocHost(&host, kSize * sizeof(*host)));
        if (at + n > kSize) {
            CUDA_CHECK(cudaStreamSynchronize(s));
            at = 0;
        }
        at += n;
        return host + at - n;
    }
};

struct Context {
    ggml_backend_cuda_context cuda;
    TileRing tiles;
    explicit Context(int device) : cuda(device) {}
};
}  // namespace

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context&, int, int) {
    return std::make_unique<CachingPool>();
}
ggml_backend_cuda_context::ggml_backend_cuda_context(int d) : device(d) {}
ggml_backend_cuda_context::~ggml_backend_cuda_context() {}

namespace strata::fourgbvram {

namespace {

#define STRATA_FOURGBVRAM_MMQ_TYPES(X)                                                                                \
    X(Q4_0) X(Q4_1) X(Q5_0) X(Q5_1) X(Q8_0) X(Q2_K) X(Q3_K) X(Q4_K) X(Q5_K) X(Q6_K)                             \
    X(IQ1_S) X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ3_XXS) X(IQ3_S) X(IQ4_NL) X(IQ4_XS)

int64_t pad512(int64_t n) { return (n + 511) / 512 * 512; }

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// The width of tile with which `cols` rows of x take the fewest tiles, of those the card has room for (llama.cpp's mmq.cu); 0: none
int tile_width(ggml_type t, int64_t cols, bool fallback) {
    const auto& dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    int best = 0;
    int64_t fewest = INT64_MAX;
    for (int J = 8; J <= 128 && fewest > 1; J += 8) {
        const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config(t, J, fallback, dev.cc, GGML_PREC_Q8);
        if (c.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(c, dev.cc) > dev.smpbo) continue;
        const int64_t n = (cols + J - 1) / J;
        if (n < fewest) best = J, fewest = n;
    }
    return best;
}

}  // namespace

Mmq::Mmq() { ctx_ = new Context(ggml_cuda_get_device()); }

Mmq::~Mmq() { delete (Context*) ctx_; }

bool Mmq::fits(int type, int64_t w_rows, int64_t w_cols) {
    const ggml_type t = (ggml_type) type;
    switch (t) {
#define X(T) case GGML_TYPE_##T:
        STRATA_FOURGBVRAM_MMQ_TYPES(X)
#undef X
        break;
        default: return false;
    }
    return w_cols % ggml_blck_size(t) == 0 && tile_width(t, 1, w_rows % 128 != 0) > 0;
}

size_t Mmq::q8_bytes(int64_t rows, int64_t cols) {
    return (size_t) rows * (size_t) (pad512(cols) / QK8_1_MMQ) * sizeof(block_q8_1_mmq) + 128 * sizeof(block_q8_1_mmq);
}

bool Mmq::half_sums(int type) { return mmq_get_q8_1_ds_layout((ggml_type) type) == MMQ_Q8_1_DS_LAYOUT_DS4; }

bool Mmq::split_exact(int type, int64_t w_rows) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    for (int J = 8; J <= 128; J += 8) {
        const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config((ggml_type) type, J, w_rows % 128 != 0, cc, GGML_PREC_Q8);
        if (c.type != GGML_TYPE_COUNT && c.stream_k) return false;
    }
    return true;
}

void Mmq::quantize(const float* x, const int32_t* ids, void* xq, int type, int64_t cols, int64_t ld, int64_t rows,
                   void* stream) {
    if (rows <= 0) return;
    quantize_mmq_q8_1_cuda(x, GGML_TYPE_F32, ids, xq, (ggml_type) type, cols, ld, rows * ld, rows * ld, pad512(cols), rows, 1, 1,
                           (cudaStream_t) stream);
    ck("mmq quantize");
}

bool Mmq::reads_by_index(int, int64_t) { return false; }

bool Mmq::int8(int, int64_t) { return false; }

bool Mmq::llama() { return true; }

Mmq::Work Mmq::work(int, int64_t, int64_t, int64_t, bool, int64_t) { return {}; }

void Mmq::mul_at(const void*, const int64_t*, int, int64_t, int64_t, int, const void*, const int32_t*, const int32_t*,
                 int64_t, int64_t, float*, int64_t, void*, const int32_t*) {
    throw std::logic_error("strata-fourgbvram prompt product: matrices at offsets need int8() (mmq_own.cu)");
}

void Mmq::give(float*, size_t, void*, size_t, void*) {}

void Mmq::mul(const void* w, int type, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
              const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
              int64_t ld_dst, void* stream, const int32_t* from) {
    if (from) throw std::logic_error("strata-fourgbvram prompt product: llama.cpp's tiles read no rows by index");
    if (n <= 0 || max_rows <= 0) return;
    const ggml_type t = (ggml_type) type;
    const bool fallback = w_rows % 128 != 0;
    const cudaStream_t s = (cudaStream_t) stream;
    Context& ctx = *(Context*) ctx_;

    mmq_args a = {};
    a.x = (const char*) w;
    a.type_x = t;
    a.y = (const int*) xq;
    a.dst = dst;
    a.type_dst = GGML_TYPE_F32;
    a.ncols_x = w_cols;
    a.nrows_x = w_rows;
    a.stride_row_x = w_cols / ggml_blck_size(t);
    a.ncols_y = total_rows;
    a.ncols_dst = total_rows;
    a.nrows_dst = ld_dst;
    a.nchannels_x = n;
    a.nchannels_y = 1;   // the list of tiles names the matrices
    a.stride_channel_x = (int64_t) (stride / ggml_type_size(t));
    a.nsamples_x = 1;
    a.nsamples_y = 1;
    if (!bounds) {
        a.J_best = tile_width(t, total_rows, fallback);
        a.ntj = (total_rows + a.J_best - 1) / a.J_best;
    } else {
        // the bounds on the host: the caller's own copy (mirror()), or fetched
        const char *dev = (const char*) mirror_dev_, *b = (const char*) bounds;
        const int32_t* h = nullptr;
        std::vector<int32_t> fetched;
        if (dev && b >= dev && b + ((size_t) n + 1) * sizeof(int32_t) <= dev + mirror_bytes_) {
            h = (const int32_t*) ((const char*) mirror_host_ + (b - dev));
        } else {
            fetched.resize((size_t) n + 1);
            CUDA_CHECK(cudaStreamSynchronize(s));
            CUDA_CHECK(cudaMemcpy(fetched.data(), bounds, fetched.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            h = fetched.data();
        }
        static const bool by_max = [] {
            const char* v = std::getenv("STRATA_MMQ_WIDTH");
            return v && std::string(v) == "max";
        }();
        int with = 0;
        for (int e = 0; e < n; ++e) with += h[e + 1] > h[e];
        if (with == 0) return;
        const int J = tile_width(t, by_max ? max_rows : (h[n] - h[0] + with - 1) / with, fallback);
        size_t tiles = 0;
        for (int e = 0; e < n; ++e) tiles += (size_t) (h[e + 1] - h[e] + J - 1) / J;
        ggml_cuda_mm_id_tile_spec* spec = ctx.tiles.take(tiles, s);
        a.tile_spec = spec;
        for (int e = 0; e < n; ++e)
            for (int lo = h[e]; lo < h[e + 1]; lo += J) *spec++ = {e, lo, std::min(lo + J, h[e + 1]), 0};
        a.ids_dst = ids;
        a.J_best = J;
        a.ntj = (int64_t) tiles;
    }
    switch (t) {
#define X(T) case GGML_TYPE_##T: mul_mat_q_case<GGML_TYPE_##T, GGML_PREC_Q8>(ctx.cuda, a, s); break;
        STRATA_FOURGBVRAM_MMQ_TYPES(X)
#undef X
        default: throw std::runtime_error("mmq: tensor type " + std::to_string(type) + " is not built");
    }
    ck("mmq product");
}

}  // namespace strata::fourgbvram
