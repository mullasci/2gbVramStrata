// guess.cpp - what better rounding to Q5_K could be worth, before any model is run: random normal weights in the shape of each dense matrix,
// with the importance of its input columns as imat.py wrote it.  The error that counts is the one the matrix's output gets: the sum over the
// columns of (rounded - weight)^2 times the column's mean squared input.  Three roundings:
//   ref    what --dense-type q5_k does now: ggml's reference, which weighs an error by the weight's own size
//   fine   ggml's quantizer for importance data, given ones: its finer search alone, no data needed
//   imat   the same with the data
//   g++ -O2 -std=c++20 -pthread -I GGML/include guess.cpp -o guess -L LIB -lggml-base -Wl,-rpath,LIB        guess DENSE.TXT [ROWS]
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    std::ifstream f(argv[1]);
    const int rows = argc > 2 ? std::atoi(argv[2]) : 256;
    struct M { std::string name; std::vector<float> w; double e[3] = {}; double all = 0; };
    std::vector<M> ms;
    for (std::string line; std::getline(f, line);) {
        std::istringstream s(line); M m; size_t n; double count;
        s >> m.name >> n >> count; m.w.resize(n);
        for (float& x : m.w) s >> x;
        ms.push_back(std::move(m));
    }
    ggml_quantize_init(GGML_TYPE_Q5_K);
    const auto work = [&](int t, int nt) {
        for (size_t k = t; k < ms.size(); k += nt) {
            M& m = ms[k]; const int64_t n = (int64_t) m.w.size();
            std::mt19937 rng((unsigned) k); std::normal_distribution<float> d(0.f, 0.02f);
            std::vector<float> x(n * rows), y(n * rows), ones(n, 1.f);
            for (float& v : x) v = d(rng);
            std::vector<char> q(ggml_row_size(GGML_TYPE_Q5_K, n) * rows);
            for (int way = 0; way < 3; ++way) {
                ggml_quantize_chunk(GGML_TYPE_Q5_K, x.data(), q.data(), 0, rows, n, way == 0 ? nullptr : way == 1 ? ones.data() : m.w.data());
                ggml_get_type_traits(GGML_TYPE_Q5_K)->to_float(q.data(), y.data(), n * rows);
                for (int64_t i = 0; i < n * rows; ++i) { const double e = y[i] - x[i]; m.e[way] += e * e * m.w[i % n]; }
            }
            for (int64_t i = 0; i < n * rows; ++i) m.all += (double) x[i] * x[i] * m.w[i % n];
        }
    };
    std::vector<std::thread> th; const int nt = (int) std::max(1u, std::thread::hardware_concurrency());
    for (int t = 0; t < nt; ++t) th.emplace_back(work, t, nt);
    for (auto& t : th) t.join();
    std::map<std::string, std::vector<const M*>> kinds;
    for (const M& m : ms) { const std::string s = m.name.substr(m.name.find('.', 4) + 1); kinds[s.substr(0, s.rfind('.'))].push_back(&m); }
    std::printf("| Matrices | How many | Error of the output now | fine, squared error against now | imat | Spread of the importance |\n|---|---:|---:|---:|---:|---:|\n");
    double sum[3] = {}; int n = 0;
    for (const auto& [name, v] : kinds) {
        double now = 0, a = 0, b = 0, spread = 0;
        for (const M* m : v) {
            now += std::sqrt(m->e[0] / m->all); a += m->e[1] / m->e[0]; b += m->e[2] / m->e[0];
            double s = 0, l = 0; for (float w : m->w) { s += w; l += std::log(std::max(w, 1e-20f)); }
            spread += (s / m->w.size()) / std::exp(l / m->w.size());   // the arithmetic mean over the geometric one: 1 if all columns count alike
        }
        const double c = (double) v.size();
        std::printf("| %s | %zu | %.2f%% | %.3f | %.3f | %.2f |\n", name.c_str(), v.size(), 100 * now / c, a / c, b / c, spread / c);
        sum[0] += now; sum[1] += a; sum[2] += b; n += (int) v.size();
    }
    std::printf("| all | %d | %.2f%% | %.3f | %.3f | |\n", n, 100 * sum[0] / n, sum[1] / n, sum[2] / n);
}
