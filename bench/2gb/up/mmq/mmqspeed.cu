// mmqspeed.cu - the products of a prompt batch with llama.cpp's MMQ kernels, alone: the pinned version (3cf0325) or, with -DNEW, a newer
// one, in the formats, shapes and batch sizes this fork uses on the GTX 1050.  build.sh makes one program of each.
//
//   mmqspeed [SECONDS a case] [OUT]     one line a case: ms a launch set (the median of 7 blocks of launches); OUT: the products, for cmp.py
//
// Experts: 256 with a skewed popularity, 8 a token; the 35% with the most tokens are the card's, as the engine shares them out.  "one":
// one launch as wide as the busiest expert needs (the engine's default); "8,16,32": a launch a size class (STRATA_FOURGBVRAM_STAGED_TILES);
// with NEW also "avg": one launch, the tile's width from the average expert, as the newer llama.cpp does it.
#include "common.cuh"
#ifdef NEW
#include "common-context.cuh"
#include "graph.cuh"
#include "internal-ops.cuh"
#include "mmid.cuh"
#endif
#include "mmq.cuh"
#include "quantize.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <numeric>
#include <random>
#include <vector>

// ---- the host symbols of ggml-cuda.cu the kernels use
[[noreturn]] void ggml_cuda_error(const char* s, const char*, const char* f, int l, const char* m) { std::fprintf(stderr, "%s: %s at %s:%d\n", m, s, f, l); std::abort(); }
int ggml_cuda_get_device() { return 0; }
void ggml_cuda_set_device(int) {}
const ggml_cuda_device_info& ggml_cuda_info() {
    static ggml_cuda_device_info in = [] {
        ggml_cuda_device_info i = {}; cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); i.device_count = i.physical_device_count = 1;
        auto& d = i.devices[0]; d.cc = 100 * p.major + 10 * p.minor; d.nsm = p.multiProcessorCount; d.smpb = p.sharedMemPerBlock;
        int o = 0; cudaDeviceGetAttribute(&o, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0); d.smpbo = o; d.warp_size = 32; return i; }();
    return in;
}
struct Pool : ggml_cuda_pool {
    void* alloc(size_t n, size_t* a) override { void* p = nullptr; cudaMalloc(&p, n); *a = n; return p; }
    void free(void* p, size_t) override { cudaFree(p); }
};
#ifdef NEW
std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context&, int, int) { return std::make_unique<Pool>(); }
ggml_backend_cuda_context::ggml_backend_cuda_context(int d) : device(d) {}
ggml_cuda_internal_async::~ggml_cuda_internal_async() {}
bool ggml_cuda_kernel_can_use_pdl(const void*) { return false; }   // sm_90 and newer
#else
std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(int, int) { return std::make_unique<Pool>(); }
#endif
ggml_backend_cuda_context::~ggml_backend_cuda_context() {}

#define TYPES(X) X(Q8_0) X(Q4_K) X(Q5_K) X(Q6_K) X(IQ2_XS) X(IQ2_S) X(IQ3_XXS)
static void ok(const char* what) { const cudaError_t e = cudaGetLastError(); if (e) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); } }
template <class T> T* dev(const std::vector<T>& v, size_t more = 0) {
    T* p = nullptr; if (cudaMalloc(&p, (v.size() + more) * sizeof(T))) { ok("malloc"); std::exit(1); }
    cudaMemset(p, 0, (v.size() + more) * sizeof(T)); cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice); return p;
}
static void run(ggml_backend_cuda_context& c, const mmq_args& a) {
    switch (a.type_x) {
#ifdef NEW
#define X(T) case GGML_TYPE_##T: mul_mat_q_case<GGML_TYPE_##T, GGML_PREC_Q8>(c, a, nullptr); break;
#else
#define X(T) case GGML_TYPE_##T: mul_mat_q_case<GGML_TYPE_##T>(c, a, nullptr); break;
#endif
        TYPES(X)
#undef X
        default: std::abort();
    }
}
#ifdef NEW
static int width(ggml_type t, int64_t cols, bool fb) {
    int best = 0, n = INT32_MAX; const auto& d = ggml_cuda_info().devices[0];
    for (int J = 8; J <= 128 && n > 1; J += 8) { const auto k = ggml_cuda_mmq_get_config(t, J, fb, d.cc, GGML_PREC_Q8);
        if (k.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(k, d.cc) > d.smpbo) continue;
        const int m = (int) ((cols + J - 1) / J); if (m < n) best = J, n = m; }
    return best;
}
#endif

int main(int argc, char** argv) {
    const double secs = argc > 1 ? std::atof(argv[1]) : 1; FILE* out = argc > 2 ? std::fopen(argv[2], "wb") : nullptr;
#ifdef NEW
    ggml_backend_cuda_context ctx(0);
#else
    ggml_backend_cuda_context ctx(0);
#endif
    struct Case { const char* model; ggml_type t; int rows, cols, batch, share; };   // share: % of the experts the card has; 0: a dense matrix
    const Case cases[] = {{"Qwen3.6", GGML_TYPE_Q5_K, 4096, 2048, 384, 0}, {"Qwen3.6", GGML_TYPE_Q5_K, 2048, 4096, 384, 0},
        {"Qwen3.6", GGML_TYPE_Q5_K, 512, 2048, 384, 0}, {"Qwen3.6", GGML_TYPE_Q4_K, 1024, 2048, 384, 35}, {"Qwen3.6", GGML_TYPE_Q5_K, 2048, 512, 384, 35},
        {"Qwen4", GGML_TYPE_Q6_K, 4096, 2048, 128, 0}, {"Qwen4", GGML_TYPE_Q5_K, 8192, 2048, 128, 0}, {"Qwen4", GGML_TYPE_Q8_0, 2048, 2048, 128, 0},
        {"Qwen4", GGML_TYPE_IQ2_XS, 1024, 2048, 128, 35}, {"Qwen4", GGML_TYPE_IQ2_S, 1024, 2048, 128, 35}, {"Qwen4", GGML_TYPE_IQ2_S, 2048, 512, 128, 35},
        {"Qwen4", GGML_TYPE_IQ3_XXS, 2048, 512, 128, 35}};
    for (const Case& k : cases) {
        std::mt19937 g(11); std::normal_distribution<double> N;
        std::vector<int> rows;                               // of each of the card's experts
        if (k.share) {
            std::vector<double> pop(256); for (double& p : pop) p = std::exp(1.0 * N(g));
            std::vector<int> n(256); std::exponential_distribution<double> E;
            for (int t = 0; t < k.batch; ++t) { std::vector<std::pair<double, int>> s; for (int e = 0; e < 256; ++e) s.push_back({E(g) / pop[e], e});
                std::partial_sort(s.begin(), s.begin() + 8, s.end()); for (int j = 0; j < 8; ++j) ++n[s[j].second]; }
            std::vector<int> by; for (int e = 0; e < 256; ++e) if (n[e]) by.push_back(n[e]);
            std::sort(by.begin(), by.end(), std::greater<int>()); by.resize(by.size() * k.share / 100); std::shuffle(by.begin(), by.end(), g);
            by.resize(std::min<size_t>(by.size(), 24)); rows = by;      // about what the 32 MiB staging buffer holds
        } else rows = {k.batch};
        const int m = (int) rows.size(), total = std::accumulate(rows.begin(), rows.end(), 0), most = *std::max_element(rows.begin(), rows.end());
        const size_t bs = ggml_type_size(k.t), bl = ggml_blck_size(k.t), blocks = (size_t) k.rows * k.cols / bl;
        std::vector<uint8_t> w(blocks * bs * m); for (auto& b : w) b = (uint8_t) g();
        for (size_t b = 0; b < blocks * m; ++b) { uint8_t* p = &w[b * bs]; const uint8_t h[2] = {(uint8_t) g(), 0x1c};   // finite, similar scales
            if (k.t == GGML_TYPE_Q6_K) p[bs - 2] = h[0], p[bs - 1] = h[1]; else { p[0] = h[0], p[1] = h[1];
                if (k.t == GGML_TYPE_Q4_K || k.t == GGML_TYPE_Q5_K) p[2] = h[0], p[3] = h[1]; } }
        std::vector<float> x((size_t) total * k.cols); for (float& v : x) v = (float) N(g);
        std::vector<int32_t> ids(total + 128); std::iota(ids.begin(), ids.end(), 0);
        uint8_t* dw = dev(w, 1 << 20); float* dx = dev(x); int32_t* di = dev(ids); float* dy; void* dq;
        const int64_t pad = (k.cols + 511) / 512 * 512;
        cudaMalloc(&dy, (size_t) total * k.rows * 4); cudaMalloc(&dq, (size_t) (total + 128) * (pad / QK8_1_MMQ) * sizeof(block_q8_1_mmq)); ok("buffers");
#ifdef NEW
        quantize_mmq_q8_1_cuda(dx, GGML_TYPE_F32, nullptr, dq, k.t, k.cols, k.cols, 0, 0, pad, total, 1, 1, nullptr);
#else
        quantize_mmq_q8_1_cuda(dx, nullptr, dq, k.t, k.cols, k.cols, 0, 0, pad, total, 1, 1, nullptr);
#endif
        ok("quantize");
        for (const char* way : {"one", "8,16,32", "avg"}) {
            const std::string s = way; if (!k.share && s != "one") continue;
#ifndef NEW
            if (s == "avg") continue;
#endif
            const std::vector<int> lim = s == "8,16,32" ? std::vector<int>{8, 16, 32, 1 << 30} : std::vector<int>{1 << 30};
            std::vector<mmq_args> launches; std::vector<void*> bufs;
            // the rows lie class after class
            std::vector<int> cls(m), first(m); for (int e = 0; e < m; ++e) while (rows[e] > lim[cls[e]]) ++cls[e];
            int at = 0; for (size_t c = 0; c < lim.size(); ++c) for (int e = 0; e < m; ++e) if (cls[e] == (int) c) first[e] = at, at += rows[e];
            int widest = 0;
            for (size_t c = 0; c < lim.size(); ++c) {
                int top = 0, sum = 0, n = 0; for (int e = 0; e < m; ++e) if (cls[e] == (int) c) top = std::max(top, rows[e]), sum += rows[e], ++n;
                if (!top) continue;
                mmq_args a = {}; a.x = (const char*) dw; a.type_x = k.t; a.y = (const int*) dq; a.dst = dy; a.ncols_x = k.cols; a.nrows_x = k.rows;
                a.stride_row_x = k.cols / bl; a.ncols_y = total; a.ncols_dst = total; a.nrows_dst = k.rows; a.nchannels_x = m;
                a.stride_channel_x = (int64_t) blocks; a.nsamples_x = a.nsamples_y = 1;
#ifdef NEW
                const int J = width(k.t, !k.share ? k.batch : s == "avg" ? (sum + n - 1) / n : top, k.rows % 128 != 0); widest = std::max(widest, J);
                a.type_dst = GGML_TYPE_F32; a.nchannels_y = 1; a.J_best = J;
                if (k.share) {
                    std::vector<ggml_cuda_mm_id_tile_spec> sp;
                    for (int e = 0; e < m; ++e) if (cls[e] == (int) c) for (int lo = 0; lo < rows[e]; lo += J) sp.push_back({e, first[e] + lo, first[e] + std::min(lo + J, rows[e]), 0});
                    a.ids_dst = di; a.tile_spec = dev(sp); bufs.push_back((void*) a.tile_spec); a.ntj = (int64_t) sp.size();
                } else a.ntj = (k.batch + J - 1) / J;
#else
                a.nchannels_y = m; a.ncols_max = a.ncols_opt = k.share ? top : k.batch;
                if (k.share) { std::vector<int32_t> b(m + 1); int run = 0; for (int e = 0; e < m; ++e) { b[e] = cls[e] == (int) c ? first[e] : -1; }
                    // an expert of another class has no rows: its bounds meet.  Rows of a class are in the experts' order, so bounds ascend.
                    int start = -1; for (int e = 0; e < m; ++e) if (cls[e] == (int) c) { start = first[e]; break; }
                    run = start; for (int e = 0; e < m; ++e) { b[e] = run; if (cls[e] == (int) c) run += rows[e]; } b[m] = run;
                    a.ids_dst = di; a.expert_bounds = dev(b); bufs.push_back((void*) a.expert_bounds); }
#endif
                launches.push_back(a);
            }
            const auto go = [&](int n) { cudaDeviceSynchronize(); const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < n; ++i) for (auto& a : launches) run(ctx, a);
                cudaDeviceSynchronize(); ok("product"); return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
            go(2); const int n = std::max(1, (int) (secs / 7 / (go(4) / 4)));
            std::vector<double> t; for (int i = 0; i < 7; ++i) t.push_back(go(n) / n * 1e3); std::sort(t.begin(), t.end());
            std::printf("%s | %s | %d x %d | %d rows, %d matrices, busiest %d | %s | %.4f | %.4f-%.4f | J %d\n", k.model, ggml_type_name(k.t), k.rows, k.cols, total, m, most, way, t[3], t[0], t[6], widest);
            std::fflush(stdout);
            if (out && s != "8,16,32") { std::vector<float> y((size_t) total * k.rows); cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost); std::fwrite(y.data(), 4, y.size(), out); }
            for (void* p : bufs) cudaFree(p);
        }
        cudaFree(dw); cudaFree(dx); cudaFree(di); cudaFree(dy); cudaFree(dq);
    }
    if (out) std::fclose(out);
}
