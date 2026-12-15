// tools/host_bw.cpp - the host's sustained read bandwidth with AVX2 loads, by thread count: the planner's
// --cpu-gbs x --cpu-eff ceiling for experts computed on the host (docs/PLAN-2GB.md).
//
//   g++ -O3 -march=native -fopenmp -o host_bw tools/host_bw.cpp && ./host_bw [GiB]
//
// It reads a buffer much larger than the last-level cache, so every pass comes from DRAM.  The engine's expert
// kernels also decode and multiply, so they reach less than this; it is the bound, not the expected rate.
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    const double gib = argc > 1 ? std::atof(argv[1]) : 4.0;
    const size_t bytes = (size_t)(gib * (1ull << 30)) & ~(size_t)4095;
    const size_t n = bytes / sizeof(__m256i);
    auto* p = static_cast<__m256i*>(std::aligned_alloc(64, bytes));
    if (!p) {
        std::printf("could not allocate %.1f GiB\n", gib);
        return 1;
    }
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) p[i] = _mm256_set1_epi64x((long long)i);   // first touch, spread over the threads

    const int max_t = omp_get_max_threads();
    std::vector<int> counts = {1, 2, 4, max_t / 2, max_t};
    std::sort(counts.begin(), counts.end());
    counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
    std::printf("buffer %.1f GiB, up to %d threads\n", bytes / double(1ull << 30), max_t);
    for (int t : counts) {
        if (t < 1) continue;
        omp_set_num_threads(t);
        double best = 0;
        uint64_t sink = 0;
        for (int run = 0; run < 5; ++run) {
            auto t0 = std::chrono::steady_clock::now();
            uint64_t acc_all = 0;
#pragma omp parallel reduction(^ : acc_all)
            {
                __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
#pragma omp for schedule(static) nowait
                for (size_t i = 0; i < n; i += 4) {
                    a0 = _mm256_xor_si256(a0, _mm256_load_si256(p + i));
                    a1 = _mm256_xor_si256(a1, _mm256_load_si256(p + i + 1));
                    a2 = _mm256_xor_si256(a2, _mm256_load_si256(p + i + 2));
                    a3 = _mm256_xor_si256(a3, _mm256_load_si256(p + i + 3));
                }
                __m256i x = _mm256_xor_si256(_mm256_xor_si256(a0, a1), _mm256_xor_si256(a2, a3));
                alignas(32) uint64_t lanes[4];
                _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), x);
                acc_all ^= lanes[0] ^ lanes[1] ^ lanes[2] ^ lanes[3];
            }
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            best = std::max(best, bytes / s / 1e9);
            sink ^= acc_all;
        }
        std::printf("threads %2d  %6.1f GB/s%s\n", t, best, sink == 0x9e3779b97f4a7c15ull ? " " : "");
    }
    std::free(p);
    return 0;
}
