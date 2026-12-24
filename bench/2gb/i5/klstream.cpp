// klstream.cpp IDS NV REF.f32 OUT.tsv [REF2.f32 OUT2.tsv ...] < TEST.f32 - klpos.cpp for logits that need not be kept: the
// rows on the standard input against the same rows of each REF, a line a row in its OUT: the row, its token, KL(ref || test)
// in nats, each side's likeliest token and its probability, and the log-probability each gives the text's next token.
//   g++ -O3 -march=native -std=c++17 -pthread klstream.cpp -o klstream
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr int kBlock = 32, kThreads = 6;
struct Side { double z; long top; };   // the log of the sum of exponentials, and the likeliest

Side side(const float* r, size_t nv) {
    const float* m = std::max_element(r, r + nv);
    double z = 0;
    for (size_t k = 0; k < nv; ++k) z += std::exp((double) r[k] - *m);
    return {std::log(z) + *m, m - r};
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 5 || argc % 2 == 0) { std::fprintf(stderr, "klstream IDS NV REF OUT [REF OUT ...] < TEST\n"); return 2; }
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
    const size_t nv = std::strtoul(argv[2], nullptr, 10);
    const int refs = (argc - 3) / 2, n = (int) ids.size();
    std::vector<FILE*> in, out;
    for (int r = 0; r < refs; ++r) {
        in.push_back(std::fopen(argv[3 + 2 * r], "rb"));
        out.push_back(std::fopen(argv[4 + 2 * r], "w"));
        if (!in.back() || !out.back()) { std::fprintf(stderr, "cannot open %s or %s\n", argv[3 + 2 * r], argv[4 + 2 * r]); return 1; }
    }
    std::vector<float> test(kBlock * nv);
    std::vector<std::vector<float>> ref((size_t) refs, std::vector<float>(kBlock * nv));
    for (int at = 0; at < n;) {
        const int k = std::min(kBlock, n - at);
        const size_t got = std::fread(test.data(), 4 * nv, (size_t) k, stdin);
        for (int r = 0; r < refs; ++r)
            if (std::fread(ref[(size_t) r].data(), 4 * nv, (size_t) k, in[(size_t) r]) < got) { std::fprintf(stderr, "%s ends before row %d\n", argv[3 + 2 * r], at + (int) got); return 1; }
        std::vector<std::string> line((size_t) (k * refs));
        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; ++t)
            threads.emplace_back([&, t] {
                for (int i = t; i < (int) got; i += kThreads) {
                    const float* b = &test[(size_t) i * nv];
                    const Side sb = side(b, nv);
                    for (int r = 0; r < refs; ++r) {
                        const float* a = &ref[(size_t) r][(size_t) i * nv];
                        const Side sa = side(a, nv);
                        double kl = 0;
                        for (size_t j = 0; j < nv; ++j) { const double pa = a[j] - sa.z; kl += std::exp(pa) * (pa - (b[j] - sb.z)); }
                        const bool more = at + i + 1 < n;
                        const long next = more ? ids[(size_t) (at + i + 1)] : 0;
                        char buf[256];
                        std::snprintf(buf, sizeof buf, "%d\t%ld\t%.6f\t%ld\t%.4f\t%ld\t%.4f\t%.4f\t%.4f\n", at + i, ids[(size_t) (at + i)], kl, sa.top,
                                      std::exp(a[sa.top] - sa.z), sb.top, std::exp(b[sb.top] - sb.z), more ? a[next] - sa.z : 0, more ? b[next] - sb.z : 0);
                        line[(size_t) (i * refs + r)] = buf;
                    }
                }
            });
        for (auto& t : threads) t.join();
        for (int i = 0; i < (int) got; ++i)
            for (int r = 0; r < refs; ++r) std::fputs(line[(size_t) (i * refs + r)].c_str(), out[(size_t) r]);
        at += (int) got;
        if ((int) got < k) { std::fprintf(stderr, "the input ends at row %d of %d\n", at, n); return 1; }
    }
    if (std::getc(stdin) != EOF) { std::fprintf(stderr, "the input has more than %d rows\n", n); return 1; }
    for (FILE* o : out)
        if (std::fclose(o) != 0) return 1;
    return 0;
}
