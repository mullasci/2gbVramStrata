// nextprob.cpp IDS NV [TOP_K TOP_P] < LOGITS.f32 > OUT.tsv - how likely a model makes a given text: row i of the logits (NV floats) is what it gives
// before token i of IDS.  A line a token: i, the token, its log-probability, the likeliest token and its probability, and the
// token's probability when the worker samples (temperature 1; the TOP_K likeliest, 20, of those as many as TOP_P, 0.95, takes).  A
// row after the last token is read and left out.
//   g++ -O3 -march=native -std=c++17 -pthread nextprob.cpp -o nextprob
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) return std::fprintf(stderr, "nextprob IDS NV [TOP_K TOP_P] < LOGITS\n"), 2;
    std::ifstream f(argv[1]);
    const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<long> ids;
    for (const char* p = s.c_str(); *p;) {
        char* e;
        const long x = std::strtol(p, &e, 10);
        if (e == p) { ++p; continue; }
        ids.push_back(x);
        p = e;
    }
    const size_t nv = std::strtoul(argv[2], nullptr, 10), top_k = argc > 3 ? std::strtoul(argv[3], nullptr, 10) : 20;
    const double top_p = argc > 4 ? std::atof(argv[4]) : .95;
    constexpr int kBlock = 32, kThreads = 6;
    std::vector<float> rows(kBlock * nv);
    const auto line = [&](size_t i, const float* a) {
        const float hi = *std::max_element(a, a + nv);
        double z = 0;
        for (size_t j = 0; j < nv; ++j) z += std::exp((double) a[j] - hi);
        std::vector<int> order(nv);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + (long) top_k, order.end(), [&](int x, int y) { return a[x] > a[y] || (a[x] == a[y] && x < y); });
        double among = 0, taken = 0, mine = 0;
        for (size_t k = 0; k < top_k; ++k) among += std::exp((double) a[order[k]] - hi);
        for (size_t k = 0; k < top_k && taken < top_p * among; ++k) {   // the one that reaches TOP_P is the last one taken
            const double p = std::exp((double) a[order[k]] - hi);
            taken += p;
            if (order[k] == ids[i]) mine = p;
        }
        char b[160];
        std::snprintf(b, sizeof b, "%zu\t%ld\t%.6f\t%d\t%.6f\t%.6f\n", i, ids[i], a[ids[i]] - hi - std::log(z), order[0], 1 / z, mine / taken);
        return std::string(b);
    };
    for (size_t at = 0;;) {
        const size_t got = std::fread(rows.data(), 4 * nv, kBlock, stdin), m = at < ids.size() ? std::min(got, ids.size() - at) : 0;
        std::vector<std::string> out(m);
        std::vector<std::thread> t;
        for (size_t k = 0; k < kThreads; ++k) t.emplace_back([&, k] { for (size_t i = k; i < m; i += kThreads) out[i] = line(at + i, &rows[i * nv]); });
        for (auto& x : t) x.join();
        for (const std::string& l : out) std::fputs(l.c_str(), stdout);
        at += got;
        if (got < kBlock) {
            if (at == ids.size() || at == ids.size() + 1) return std::fclose(stdout) != 0;
            return std::fprintf(stderr, "%zu rows for %zu tokens\n", at, ids.size()), 1;
        }
    }
}
