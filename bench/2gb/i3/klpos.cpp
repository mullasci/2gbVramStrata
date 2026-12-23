// klpos.cpp REF.f32 TEST.f32 IDS NV - two files of logits, a line a row (TSV): the row, its token, KL(ref || test) in
// nats, each side's likeliest token and its probability, and the log-probability each side gives the text's next token.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>
int main(int argc, char** argv) {
    if (argc < 5) return 2;
    const size_t nv = std::strtoul(argv[4], nullptr, 10);
    std::ifstream f(argv[3]);
    const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<long> ids;
    for (const char* p = s.c_str(); *p;) {
        char* e;
        const long x = std::strtol(p, &e, 10);
        if (e == p) { ++p; continue; }
        ids.push_back(x);
        p = e;
    }
    struct Row { double kl, next_a, next_b, p_a, p_b; long top_a, top_b; bool ok; };
    const int n = (int) ids.size(), T = 8;
    std::vector<Row> out(n);
    std::vector<std::thread> threads;
    for (int t = 0; t < T; ++t)
        threads.emplace_back([&, t] {
            FILE *a = std::fopen(argv[1], "rb"), *b = std::fopen(argv[2], "rb");
            std::vector<float> ra(nv), rb(nv);
            for (int i = t; a && b && i < n; i += T) {
                fseeko(a, (off_t) i * nv * 4, SEEK_SET);
                fseeko(b, (off_t) i * nv * 4, SEEK_SET);
                if (std::fread(ra.data(), 4, nv, a) != nv || std::fread(rb.data(), 4, nv, b) != nv) break;
                const auto ma = std::max_element(ra.begin(), ra.end()), mb = std::max_element(rb.begin(), rb.end());
                double za = 0, zb = 0, kl = 0;
                for (size_t k = 0; k < nv; ++k) { za += std::exp((double) ra[k] - *ma); zb += std::exp((double) rb[k] - *mb); }
                const double la = std::log(za) + *ma, lb = std::log(zb) + *mb;
                for (size_t k = 0; k < nv; ++k) { const double pa = ra[k] - la; kl += std::exp(pa) * (pa - (rb[k] - lb)); }
                const bool more = i + 1 < n;
                out[i] = {kl, more ? ra[ids[i + 1]] - la : 0, more ? rb[ids[i + 1]] - lb : 0, std::exp(*ma - la),
                          std::exp(*mb - lb), ma - ra.begin(), mb - rb.begin(), true};
            }
            if (a) std::fclose(a);
            if (b) std::fclose(b);
        });
    for (auto& t : threads) t.join();
    for (int i = 0; i < n; ++i) {
        const Row& r = out[i];
        if (!r.ok) { std::fprintf(stderr, "row %d is not in both files\n", i); return 1; }
        std::printf("%d\t%ld\t%.6f\t%ld\t%.4f\t%ld\t%.4f\t%.4f\t%.4f\n", i, ids[i], r.kl, r.top_a, r.p_a, r.top_b, r.p_b, r.next_a, r.next_b);
    }
    return 0;
}
