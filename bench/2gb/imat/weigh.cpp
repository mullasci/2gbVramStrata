// weigh.cpp - a dense matrix rounded with importance data (imat.py's), for errors.py and ../review/kl4/q4parts.py: a shared library, called
// through ctypes.  WAY: 0 ggml's reference, which --dense-type uses now; 1 ggml's quantizer for importance data, given ones; 2 given the data.
//   g++ -O2 -std=c++20 -shared -fPIC -pthread -I GGML/include weigh.cpp -o weigh.so -L LIB -lggml-base -Wl,-rpath,LIB
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace {
template <class F> void rows_in_parallel(int64_t rows, int threads, F work) {   // work(first, last), 64 rows at a time
    std::atomic<int64_t> next{0}; std::vector<std::thread> t;
    for (int i = 0; i < threads; ++i) t.emplace_back([&] { for (int64_t a; (a = next.fetch_add(64)) < rows;) work(a, std::min(rows, a + 64)); });
    for (auto& x : t) x.join();
}
}  // namespace

// rows of SRC (type FROM) in type TO
extern "C" int weigh_rows(int from, int to, int way, const uint8_t* src, uint8_t* dst, int64_t n, int64_t rows, const float* importance, int threads) {
    const auto to_float = ggml_get_type_traits((ggml_type) from)->to_float;
    if (!to_float || (way == 2 && !importance)) return 1;
    const size_t a = ggml_row_size((ggml_type) from, n), b = ggml_row_size((ggml_type) to, n); const std::vector<float> ones((size_t) n, 1.f);
    ggml_quantize_init((ggml_type) to);
    rows_in_parallel(rows, threads, [&](int64_t r0, int64_t r1) {
        std::vector<float> x((size_t) (n * (r1 - r0))); to_float(src + r0 * a, x.data(), n * (r1 - r0));
        ggml_quantize_chunk((ggml_type) to, x.data(), dst + r0 * b, 0, r1 - r0, n, way == 0 ? nullptr : way == 1 ? ones.data() : importance);
    });
    return 0;
}

// OUT: the matrix's output, squared, and its squared errors with N_WAYS roundings (types TO, ways WAY), each weighed by the importance of its column
extern "C" int weigh_errors(int from, const uint8_t* src, int64_t n, int64_t rows, const float* importance, int ways, const int* to, const int* way, double* out, int threads) {
    const auto to_float = ggml_get_type_traits((ggml_type) from)->to_float;
    if (!to_float || !importance) return 1;
    const size_t a = ggml_row_size((ggml_type) from, n); const std::vector<float> ones((size_t) n, 1.f); std::mutex mu;
    for (int k = 0; k <= ways; ++k) out[k] = 0;
    for (int k = 0; k < ways; ++k) ggml_quantize_init((ggml_type) to[k]);
    rows_in_parallel(rows, threads, [&](int64_t r0, int64_t r1) {
        const int64_t m = n * (r1 - r0); std::vector<float> x((size_t) m), y((size_t) m); std::vector<double> e((size_t) ways + 1); std::vector<uint8_t> q;
        to_float(src + r0 * a, x.data(), m);
        for (int64_t i = 0; i < m; ++i) e[0] += (double) x[i] * x[i] * importance[i % n];
        for (int k = 0; k < ways; ++k) {
            q.resize(ggml_row_size((ggml_type) to[k], n) * (size_t) (r1 - r0));
            ggml_quantize_chunk((ggml_type) to[k], x.data(), q.data(), 0, r1 - r0, n, way[k] == 0 ? nullptr : way[k] == 1 ? ones.data() : importance);
            ggml_get_type_traits((ggml_type) to[k])->to_float(q.data(), y.data(), m);
            for (int64_t i = 0; i < m; ++i) { const double d = (double) y[i] - x[i]; e[k + 1] += d * d * importance[i % n]; }
        }
        const std::lock_guard<std::mutex> g(mu); for (int k = 0; k <= ways; ++k) out[k] += e[k];
    });
    return 0;
}
