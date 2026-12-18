// klcmp.cpp REF.f32 TEST.f32 IDS N_VOCAB [SKIP] - two files of logit rows (row i: after the ids' first i + 1 tokens)
// compared row by row from row SKIP: KL(ref || test) of the softmaxes, the likeliest token alike or not, and each
// file's perplexity on the next id.  Prints one summary line.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
int main(int argc, char** argv) {
    if (argc < 5) return 2;
    const size_t nv = std::strtoul(argv[4], 0, 10);
    const int skip = argc > 5 ? std::atoi(argv[5]) : 0;
    std::ifstream fi(argv[3]);
    std::string s((std::istreambuf_iterator<char>(fi)), std::istreambuf_iterator<char>());
    std::vector<long> ids;
    for (const char* p = s.c_str(); *p;) { char* e; long x = std::strtol(p, &e, 10); if (e == p) { ++p; continue; } ids.push_back(x); p = e; }
    FILE* a = std::fopen(argv[1], "rb");
    FILE* b = std::fopen(argv[2], "rb");
    if (!a || !b) { std::fprintf(stderr, "open failed\n"); return 1; }
    std::vector<float> ra(nv), rb(nv);
    std::vector<double> kls;
    double nll_a = 0, nll_b = 0;
    long same = 0, rows = 0, scored = 0;
    for (size_t i = 0;; ++i) {
        if (std::fread(ra.data(), 4, nv, a) != nv || std::fread(rb.data(), 4, nv, b) != nv) break;
        if ((int) i < skip) continue;
        const float ma = *std::max_element(ra.begin(), ra.end()), mb = *std::max_element(rb.begin(), rb.end());
        double za = 0, zb = 0;
        for (size_t k = 0; k < nv; ++k) { za += std::exp((double) ra[k] - ma); zb += std::exp((double) rb[k] - mb); }
        const double la = std::log(za) + ma, lb = std::log(zb) + mb;   // log-sum-exp
        double kl = 0;
        for (size_t k = 0; k < nv; ++k) {
            const double pa = (double) ra[k] - la, pb = (double) rb[k] - lb;
            kl += std::exp(pa) * (pa - pb);
        }
        kls.push_back(kl);
        const size_t ia = std::max_element(ra.begin(), ra.end()) - ra.begin(), ib = std::max_element(rb.begin(), rb.end()) - rb.begin();
        same += ia == ib;
        ++rows;
        if (i + 1 < ids.size()) {
            const long t = ids[i + 1];
            nll_a += la - ra[t];
            nll_b += lb - rb[t];
            ++scored;
        }
    }
    std::vector<double> k = kls;
    std::sort(k.begin(), k.end());
    double mean = 0;
    for (double x : kls) mean += x;
    mean /= std::max<size_t>(1, kls.size());
    auto q = [&](double f) { return k.empty() ? 0.0 : k[std::min(k.size() - 1, (size_t) (f * k.size()))]; };
    std::printf("rows %ld  KL mean %.5f median %.5f p99 %.5f max %.5f  top-1 same %.2f%%  PPL ref %.4f test %.4f\n", rows,
                mean, q(0.5), q(0.99), k.empty() ? 0.0 : k.back(), 100.0 * same / std::max(1L, rows),
                std::exp(nll_a / std::max(1L, scored)), std::exp(nll_b / std::max(1L, scored)));
    return 0;
}
