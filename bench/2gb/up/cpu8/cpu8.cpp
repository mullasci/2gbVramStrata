// cpu8.cpp - U4: an expert's weight rows against 2 to 8 tokens at once.  "now": the engine's kernels, four tokens at most a pass over the
// weights; "eight": the same kernels made for up to eight (R = 5 to 8 of the templates); "poly": the PolyStrata project's eight-token
// kernels (cpu_iq_avx2_8row.inc, given with -DPOLY); "unpacked": what the engine really runs for IQ2_XS and IQ3_XXS, whose rows it unpacks once
// at load (cpu_unpack()), one token a call, IQ3_XXS four rows at once.  Every thread reads random weights of its own, 48 MiB, past the caches.
//   cpu8 [THREADS] [SECONDS a cell]      ns a weight row and token, the mean of the threads (3 runs), and the values whose bits differ
#include "../../../../src/quant/x86/dot_avx2.cpp"
#ifdef POLY
#define STRATA_POLY_IQ8_VNNI 0
#define STRATA_POLY_IQ8_FN poly8
#undef GGML_COMMON_DECL_C
#undef GGML_COMMON_IMPL_C
#include POLY
#endif
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>
namespace strata::quant { bool iq3s_own_on() noexcept { return true; } namespace generic { void dot_q2_0_q8_0_generic(int, float*, const void*, const void*) {} } }   // unused here
namespace A = strata::quant::avx2;
using Rows = void (*)(int, float*, const void*, const void* const*);
using Many = void (*)(int, int, float*, const void*, const void* const*);
#define KIND(T, one) A::rows_by_four<A::T<2>, A::T<3>, A::T<4>, A::one>, \
                     A::rows_by_eight<A::T<2>, A::T<3>, A::T<4>, A::T<5>, A::T<6>, A::T<7>, A::T<8>, A::one>
struct Kind { const char* name; int type, n; size_t block; Many now, eight; };
static const Kind kinds[] = {{"Q4_K gate/up", 12, 2048, sizeof(block_q4_K), KIND(rows_q4_K_q8_K, dot_q4_K_q8_K_opt)},
    {"Q5_K down", 13, 512, sizeof(block_q5_K), KIND(rows_q5_K_q8_K, dot_q5_K_q8_K_opt)}, {"Q6_K down", 14, 512, sizeof(block_q6_K), KIND(rows_q6_K_q8_K, dot_q6_K_q8_K_opt)},
    {"IQ2_XS gate/up", 17, 2048, sizeof(block_iq2_xs), KIND(rows_iq2_xs_q8_K, dot_iq2_xs_q8_K_opt)}, {"IQ2_S gate/up", 22, 2048, sizeof(block_iq2_s), KIND(rows_iq2_s_q8_K, dot_iq2_s_q8_K)},
    {"IQ2_S down", 22, 512, sizeof(block_iq2_s), KIND(rows_iq2_s_q8_K, dot_iq2_s_q8_K)}, {"IQ3_XXS down", 18, 512, sizeof(block_iq3_xxs), KIND(rows_iq3_xxs_q8_K, dot_iq3_xxs_q8_K_opt)}};
int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 10; const double secs = argc > 2 ? std::atof(argv[2]) : 0.1;
    const size_t bytes = 48u << 20; std::vector<std::vector<uint8_t>> W(T);
    std::vector<std::thread> mk; for (int t = 0; t < T; ++t) mk.emplace_back([&, t] { W[t].resize(bytes); std::mt19937_64 g(t + 1); auto* p = (uint64_t*) W[t].data(); for (size_t i = 0; i < bytes / 8; ++i) p[i] = g(); });
    for (auto& t : mk) t.join();
    std::printf("kind | way"); for (int m = 2; m <= 8; ++m) std::printf(" | %d tokens", m); std::printf(" | differ\n");
    for (const Kind& k : kinds) {
        const int nb = k.n / 256; const size_t row = nb * k.block, rows = bytes / row;
        for (auto& w : W) for (size_t b = 0; b + k.block <= bytes; b += k.block) {   // finite scales
            if (k.type == 14) w[b + k.block - 1] = 0x1c; else { w[b + 1] = 0x1c; if (k.type == 12 || k.type == 13) w[b + 3] = 0x1c; } }
        std::vector<block_q8_K> act(8 * nb); std::mt19937 g(5);
        for (auto& y : act) { y.d = 0.01f + (g() & 255) * 1e-4f; for (auto& q : y.qs) q = (int8_t) ((int) (g() % 255) - 127); for (int i = 0; i < 16; ++i) { int s = 0; for (int j = 0; j < 16; ++j) s += y.qs[16 * i + j]; y.bsums[i] = (int16_t) s; } }
        struct Way { const char* name; Many f; bool up = false; }; std::vector<Way> ways = {{"now", k.now}, {"eight", k.eight}};
#ifdef POLY
        static int ty; ty = k.type; ways.push_back({"poly", [](int n, int m, float* s, const void* w, const void* const* a) { strata::poly::detail::poly8(ty, n, m, s, (const uint8_t*) w, a); }});
#endif
        // the unpacked rows of every thread, and their products: a "row" of the loops below is then a group of four
        const strata::quant::Type ut = k.type == 17 ? strata::quant::Type::IQ2_XS : strata::quant::Type::IQ3_XXS; const bool can = k.type == 17 || k.type == 18;
        const size_t urow = can ? strata::quant::avx2_unpacked_row_bytes(ut, k.n) : 0; std::vector<std::vector<uint8_t>> U(can ? T : 0);
        static strata::quant::UnpackedKernels uk; static size_t ur;
        if (can) { uk = strata::quant::avx2_unpacked_kernels(ut); ur = urow; std::vector<std::thread> th;
            for (int t = 0; t < T; ++t) th.emplace_back([&, t] { U[t].resize(rows * urow + 64); strata::quant::avx2_unpack_rows(ut, k.n, W[t].data(), U[t].data(), (int64_t) rows); }); for (auto& t : th) t.join();
            ways.push_back({"unpacked", [](int n, int m, float* s, const void* w, const void* const* a) { const uint8_t* p = (const uint8_t*) w; float x[4];
                for (int i = 0; i < m; ++i) { if (uk.x4) uk.x4(n, x, p, ur, a[i]); else for (int j = 0; j < 4; ++j) uk.dot(n, x + j, p + j * ur, a[i]); s[i] = x[0]; } }, true}); }
        for (const Way& way : ways) {
            const size_t step = way.up ? 4 * urow : row, groups = way.up ? rows / 4 : rows; const int per = way.up ? 4 : 1; const auto& M = way.up ? U : W;
            std::printf("%s | %s", k.name, way.name); long long differ = 0;
            for (int m = 2; m <= 8; ++m) {
                const void* a[8]; for (int i = 0; i < 8; ++i) a[i] = &act[i * nb];
                for (size_t r = 0; r < 4000; ++r) { float x[8], y[8]; k.now(k.n, m, x, &W[0][r * per * row], a); way.f(k.n, m, y, &M[0][r * step], a); for (int i = 0; i < m; ++i) differ += std::memcmp(x + i, y + i, 4) != 0; }
                double best[3];
                for (double& b : best) {
                    std::atomic<bool> stop{false}; std::vector<double> ns(T); std::vector<std::thread> th;
                    for (int t = 0; t < T; ++t) th.emplace_back([&, t] { std::vector<block_q8_K> own(act); const void* o[8]; for (int i = 0; i < 8; ++i) o[i] = &own[i * nb];
                        size_t done = 0, r = (size_t) t * 977 % groups; float s[8]; volatile float sink = 0; const auto t0 = std::chrono::steady_clock::now();
                        while (!stop.load(std::memory_order_relaxed)) { for (int i = 0; i < 64; ++i) { way.f(k.n, m, s, &M[t][r * step], o); sink = sink + s[0]; if (++r == groups) r = 0; } done += 64 * per; }
                        ns[t] = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / done / m; });
                    std::this_thread::sleep_for(std::chrono::duration<double>(secs)); stop = true; for (auto& t : th) t.join();
                    b = 0; for (double x : ns) b += x / T;
                }
                std::printf(" | %.1f", (best[0] + best[1] + best[2]) / 3); std::fflush(stdout);
            }
            std::printf(" | %lld\n", differ);
        }
    }
}
