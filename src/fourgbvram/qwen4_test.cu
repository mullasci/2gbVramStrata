// src/fourgbvram/qwen4_test.cu - Qwen4's kernels (kernels_qwen4.cu) that qsa_test.cu leaves out, on random values in the model's shapes: the
// hyper-connections' norm, low-rank activation, mix and combine, the n-gram layer's gate, convolution input and convolution, and the
// indexer's stored and pooled keys and gathered rows.  Each against its formula (llama.cpp's qwen4exp graph) in doubles on the host, or
// to the bit where it only moves, converts or adds; and each token's values the same bits alone and among others: the engine reads a prompt in
// batches and decodes a token or two at a time.
//
// usage: fourgbvram_qwen4_test   (exit 0: everything within its bound; 77: no card)
#include "strata/fourgbvram/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::fourgbvram;
using Floats = std::vector<float>;

constexpr int E = 2048, HC = 4, W = E * HC;   // Qwen4-35B-A3B: a token's width, its residual streams, their values
constexpr int LR = 256, STRIDE = LR + HC;     // the hyper-connections' low rank, and a row of its down and inject values
constexpr int KERN = 4, DIL = 3, HIST = (KERN - 1) * DIL;   // the n-gram layer's convolution
constexpr float EPS = 1e-6f;
int bad = 0;

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
// Values on the card for as long as the object lives.
template <typename T>
struct Card {
    T* p = nullptr;
    size_t n;
    explicit Card(size_t count, int fill = 0xAA) : n(count) {
        ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
        ck(cudaMemset(p, fill, n * sizeof(T)), "fill");
    }
    explicit Card(const std::vector<T>& h) : Card(h.size()) { ck(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice), "copy"); }
    Card(const Card&) = delete;
    Card& operator=(const Card&) = delete;
    ~Card() { cudaFree(p); }
    std::vector<T> down() const {
        std::vector<T> h(n);
        ck(cudaDeviceSynchronize(), "sync");
        ck(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "read");
        return h;
    }
};

Floats random(size_t n, std::mt19937& rng, float mean = 0.f, float dev = 1.f) {
    std::normal_distribution<float> nd(mean, dev);
    Floats v(n);
    for (float& x : v) x = nd(rng);
    return v;
}
double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// A reference: every value, and how large the terms it was added up from are (what a rounding error is measured against).
struct Want {
    std::vector<double> v, size;
    explicit Want(size_t n) : v(n), size(n) {}
    void set(size_t i, double value, double terms) { v[i] = value, size[i] = std::max(terms, std::fabs(value)); }
};
constexpr double kBound = 16;   // in units of a float's rounding (2^-24) of the terms: expf's own error is one or two of them

void check(const char* what, const Floats& got, const Want& want, bool alone) {
    double worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = std::fabs((double) got[i] - want.v[i]), unit = std::max(want.size[i], 1e-30) / 16777216.0;
        worst = std::max(worst, std::isfinite(got[i]) ? d / unit : 1e30);
    }
    const bool ok = got.size() == want.v.size() && worst <= kBound;
    std::printf("%s %-34s %8zu values, at most %.1f roundings off; a token alone: %s\n", ok && alone ? "ok  " : "FAIL", what, got.size(), worst,
                alone ? "the same bits" : "OTHER BITS");
    bad += !(ok && alone);
}
void exact(const char* what, bool ok) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    bad += !ok;
}
bool same(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

// ---- the hyper-connections (build_hc_mix, build_hc_combine)

void hyper(int rows, std::mt19937& rng) {
    const std::string n = std::to_string(rows) + (rows == 1 ? " token" : " tokens");
    const Floats x = random((size_t) rows * W, rng, 0.f, 3.f), w = random(W, rng, 1.f, .2f), di = random((size_t) rows * STRIDE, rng, 0.f, 6.f),
                 gate = random((size_t) rows * W, rng, 0.f, 4.f), in = random((size_t) rows * E, rng), r0 = random((size_t) rows * W, rng, 0.f, 2.f);
    const Card<float> dx(x), dw(w), dd(di), dg(gate), di2(in);

    Card<float> y((size_t) rows * W), one(W);
    hc_norm(dx.p, dw.p, y.p, E, HC, rows, EPS, nullptr);
    Floats got = y.down();
    Want want((size_t) rows * W);
    bool alone = true;
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < HC; ++c) {
            const size_t at = ((size_t) t * HC + c) * E;
            double ss = 0;
            for (int i = 0; i < E; ++i) ss += (double) x[at + i] * x[at + i];
            const double scale = 1.0 / std::sqrt(ss / E + EPS);
            for (int i = 0; i < E; ++i) want.set(at + i, x[at + i] * scale * w[(size_t) c * E + i], 0);
        }
        hc_norm(dx.p + (size_t) t * W, dw.p, one.p, E, HC, 1, EPS, nullptr);
        alone = alone && same(one.down().data(), &got[(size_t) t * W], W);
    }
    check(("hc_norm, " + n).c_str(), got, want, alone);

    Card<float> lo((size_t) rows * LR), lo1(LR);
    hc_lo(dd.p, lo.p, LR, STRIDE, 1.f / HC, rows, nullptr);
    got = lo.down();
    Want wl((size_t) rows * LR);
    alone = true;
    for (int t = 0; t < rows; ++t) {
        for (int j = 0; j < LR; ++j) {
            const double v = di[(size_t) t * STRIDE + j] / (double) HC;
            wl.set((size_t) t * LR + j, v * sigm(v), 0);
        }
        hc_lo(dd.p + (size_t) t * STRIDE, lo1.p, LR, STRIDE, 1.f / HC, 1, nullptr);
        alone = alone && same(lo1.down().data(), &got[(size_t) t * LR], LR);
    }
    check(("hc_lo, " + n).c_str(), got, wl, alone);

    Card<float> mix((size_t) rows * E), mix1(E);
    hc_mix(dx.p, dg.p, mix.p, E, HC, rows, nullptr);
    got = mix.down();
    Want wm((size_t) rows * E);
    alone = true;
    for (int t = 0; t < rows; ++t) {
        for (int i = 0; i < E; ++i) {
            double s = 0, terms = 0;
            for (int c = 0; c < HC; ++c) {
                const size_t at = ((size_t) t * HC + c) * E + i;
                const double v = x[at] * sigm(gate[at]);
                s += v, terms += std::fabs(v);
            }
            wm.set((size_t) t * E + i, s / HC, terms / HC);
        }
        hc_mix(dx.p + (size_t) t * W, dg.p + (size_t) t * W, mix1.p, E, HC, 1, nullptr);
        alone = alone && same(mix1.down().data(), &got[(size_t) t * E], E);
    }
    check(("hc_mix, " + n).c_str(), got, wm, alone);

    Card<float> r(r0);
    hc_combine(di2.p, dd.p + LR, STRIDE, r.p, E, HC, rows, nullptr);   // the inject values follow a row's LR down values
    got = r.down();
    Want wc((size_t) rows * W);
    alone = true;
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < HC; ++c) {
            const double weight = 2.0 * sigm(di[(size_t) t * STRIDE + LR + c] / (double) HC);
            for (int i = 0; i < E; ++i) {
                const size_t at = ((size_t) t * HC + c) * E + i;
                const double add = in[(size_t) t * E + i] * weight;
                wc.set(at, r0[at] + add, std::fabs(r0[at]) + std::fabs(add));
            }
        }
        Card<float> r1(Floats(r0.begin() + (ptrdiff_t) t * W, r0.begin() + (ptrdiff_t) (t + 1) * W));
        hc_combine(di2.p + (size_t) t * E, dd.p + (size_t) t * STRIDE + LR, STRIDE, r1.p, E, HC, 1, nullptr);
        alone = alone && same(r1.down().data(), &got[(size_t) t * W], W);
    }
    check(("hc_combine, " + n).c_str(), got, wc, alone);
}

// ---- the n-gram layer (build_ple)

void gates(int rows, std::mt19937& rng) {
    const std::string n = std::to_string(rows) + (rows == 1 ? " token" : " tokens");
    Floats key = random((size_t) rows * W, rng, 0.f, 2.f);
    const Floats r = random((size_t) rows * W, rng, 0.f, 5.f), wk = random(W, rng, 1.f, .3f), wq = random(W, rng, 1.f, .3f), wc = random(W, rng, 1.f, .3f),
                 value = random((size_t) rows * E, rng, 0.f, .7f);
    for (int t = 0; t < rows; ++t)   // some keys like their query and some against it: a gate near one and near zero
        for (int c = 0; c < HC; ++c)
            if (const int kind = (t + c) % 3; kind)
                for (int i = 0; i < E; ++i) key[((size_t) t * HC + c) * E + i] += (kind == 1 ? .4f : -.4f) * r[((size_t) t * HC + c) * E + i];
    std::fill_n(key.begin(), E, 0.f);   // and one of zeros: s = 0, whose sign is 0 and whose gate a half
    const Card<float> dk(key), dr(r), dwk(wk), dwq(wq), dwc(wc), dv(value);
    Card<float> g((size_t) rows * HC), g1(HC), x((size_t) rows * W), x1(W);
    ple_gate(dk.p, dr.p, dwk.p, dwq.p, g.p, E, HC, rows, EPS, nullptr);
    const Floats got = g.down();
    Want want((size_t) rows * HC);
    bool alone = true;
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < HC; ++c) {
            const size_t at = ((size_t) t * HC + c) * E;
            double sk = 0, sq = 0, s = 0, terms = 0;
            for (int i = 0; i < E; ++i) sk += (double) key[at + i] * key[at + i], sq += (double) r[at + i] * r[at + i];
            const double ik = 1.0 / std::sqrt(sk / E + EPS), iq = 1.0 / std::sqrt(sq / E + EPS);
            for (int i = 0; i < E; ++i) {
                const double v = key[at + i] * ik * wk[(size_t) c * E + i] * (r[at + i] * iq * wq[(size_t) c * E + i]);
                s += v, terms += std::fabs(v);
            }
            s /= std::sqrt((double) E), terms /= std::sqrt((double) E);
            const double mag = std::sqrt(std::max(std::fabs(s), 1e-6)), z = s > 0 ? mag : s < 0 ? -mag : 0.0, v = sigm(z);
            // a rounding of the sum's terms moves the root by 1 / (2 mag) and the gate by g (1 - g) of that
            want.set((size_t) t * HC + c, v, v + v * (1 - v) * (mag + terms / (2 * mag)));
        }
        ple_gate(dk.p + (size_t) t * W, dr.p + (size_t) t * W, dwk.p, dwq.p, g1.p, E, HC, 1, EPS, nullptr);
        alone = alone && same(g1.down().data(), &got[(size_t) t * HC], HC);
    }
    check(("ple_gate, " + n).c_str(), got, want, alone);
    exact("ple_gate: keys of zeros give a half", got[0] == .5f);

    ple_conv_in(dv.p, g.p, dwc.p, x.p, E, HC, rows, EPS, nullptr);
    const Floats in = x.down();
    Want wi((size_t) rows * W);
    alone = true;
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < HC; ++c) {
            const double gate = got[(size_t) t * HC + c];
            double ss = 0;
            for (int i = 0; i < E; ++i) ss += std::pow(value[(size_t) t * E + i] * gate, 2);
            const double scale = 1.0 / std::sqrt(ss / E + EPS);
            for (int i = 0; i < E; ++i) wi.set(((size_t) t * HC + c) * E + i, value[(size_t) t * E + i] * gate * scale * wc[(size_t) c * E + i], 0);
        }
        ple_conv_in(dv.p + (size_t) t * E, g.p + (size_t) t * HC, dwc.p, x1.p, E, HC, 1, EPS, nullptr);
        alone = alone && same(x1.down().data(), &in[(size_t) t * W], W);
    }
    check(("ple_conv_in, " + n).c_str(), in, wi, alone);
}

// The convolution over `rows` tokens in one call, and in calls of the sizes of `pieces`: the residual against the reference, the history
// against the last inputs, and the histories kept after some of a window's tokens.
void conv(int rows, const std::vector<int>& pieces, std::mt19937& rng) {
    const Floats x = random((size_t) rows * W, rng), value = random((size_t) rows * E, rng), g = random((size_t) rows * HC, rng, .5f, .2f),
                 w = random((size_t) W * KERN, rng, 0.f, .8f), h0 = random((size_t) W * HIST, rng), r0 = random((size_t) rows * W, rng);
    const Card<float> dx(x), dv(value), dg(g), dw(w);
    Card<float> hist(h0), r(r0);
    ple_conv(dx.p, dv.p, dg.p, dw.p, hist.p, r.p, E, HC, KERN, DIL, rows, nullptr);
    const Floats got = r.down(), h1 = hist.down();
    // the input of channel ch at token t of the call: before it, from the history (oldest first)
    const auto in = [&](int t, int ch) { return t >= 0 ? x[(size_t) t * W + ch] : h0[(size_t) ch * HIST + HIST + t]; };
    Want want((size_t) rows * W);
    for (int t = 0; t < rows; ++t)
        for (int ch = 0; ch < W; ++ch) {
            double y = 0, terms = 0;
            for (int k = 0; k < KERN; ++k) {
                const double v = (double) in(t - (KERN - 1 - k) * DIL, ch) * w[(size_t) ch * KERN + k];
                y += v, terms += std::fabs(v);
            }
            const size_t at = (size_t) t * W + ch;
            const double gated = (double) value[(size_t) t * E + ch % E] * g[(size_t) t * HC + ch / E];
            want.set(at, r0[at] + gated + y * sigm(y), std::fabs(r0[at]) + std::fabs(gated) + 1.2 * terms);   // the SiLU's slope is at most 1.1
        }
    const auto after = [&](int t) {   // the history once token t is through
        Floats h((size_t) W * HIST);
        for (int ch = 0; ch < W; ++ch)
            for (int j = 0; j < HIST; ++j) h[(size_t) ch * HIST + j] = in(t + 1 - HIST + j, ch);
        return h;
    };
    bool last = same(h1.data(), after(rows - 1).data(), h1.size());

    Card<float> hp(h0), rp(r0);
    int at = 0;
    bool kept = true;
    for (const int m : pieces) {
        const size_t many = (size_t) W * HIST, stride = many + 5;   // a snapshot is a part of a longer state
        const unsigned bits = m >= 4 ? 0u : m == 3 ? 5u : (1u << m) - 1u;   // a window of up to three keeps some of its states
        Card<float> snap(3 * stride);
        ple_conv(dx.p + (size_t) at * W, dv.p + (size_t) at * E, dg.p + (size_t) at * HC, dw.p, hp.p, rp.p + (size_t) at * W, E, HC, KERN, DIL, m, nullptr,
                 bits ? snap.p : nullptr, stride, bits);
        const Floats s = bits ? snap.down() : Floats();
        for (int t = 0, k = 0; t < m && bits; ++t)
            if (bits >> t & 1u) kept = kept && same(&s[(size_t) k++ * stride], after(at + t).data(), many);
        at += m;
    }
    const Floats rq = rp.down(), hq = hp.down();
    const bool parts = at == rows && same(rq.data(), got.data(), got.size()) && same(hq.data(), h1.data(), h1.size());
    check(("ple_conv, " + std::to_string(rows) + (rows == 1 ? " token" : " tokens")).c_str(), got, want, parts);
    exact(("ple_conv, " + std::to_string(rows) + ": the history it leaves, and after a window's tokens").c_str(), last && kept);
}

// ---- the indexer's keys and rows (build_qsa_top_k)

uint16_t half_of(float f) {   // to the nearest half, a tie to the even one
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t s = u >> 16 & 0x8000u, a = u & 0x7fffffffu;
    if (a >= 0x477ff000u) return (uint16_t) (s | 0x7c00u);   // 65,520 and more, and infinity
    if (a <= 0x33000000u) return (uint16_t) s;               // 2^-25 and less
    const int e = (int) (a >> 23) - 127, drop = e < -14 ? -1 - e : 13;
    const uint32_t m = (a & 0x7fffffu) | 0x800000u, rest = m & ((1u << drop) - 1u), tie = 1u << (drop - 1);
    uint32_t q = m >> drop;
    q += rest > tie || (rest == tie && (q & 1u));
    return (uint16_t) (s | (e < -14 ? q : q + ((uint32_t) (e + 14) << 10)));
}
float float_of(uint16_t h) {
    const int e = h >> 10 & 31, m = h & 1023;
    const float v = e == 31 ? INFINITY : std::ldexp((float) (e ? m + 1024 : m), (e ? e : 1) - 25);
    return h & 0x8000 ? -v : v;
}

void keys(int dim, int blocks, std::mt19937& rng) {
    constexpr int ratio = 4;
    const int total = blocks * ratio + 3;   // an incomplete block at the end
    Floats k = random((size_t) total * dim, rng, 0.f, 2.f);
    const float odd[] = {0.f, -0.f, 65504.f, 65519.99f, 65520.f, -7e4f, 6.103515625e-5f, 6.0975552e-5f, 5.9604645e-8f, 2.9802322e-8f, 2.9802326e-8f, -4.4703484e-8f,
                         1.00048828125f, 1.00146484375f, 2049.f, 2051.f, 1e-20f};   // ties, subnormals, the largest and too large
    std::copy(std::begin(odd), std::end(odd), k.end() - (ptrdiff_t) dim);   // in the incomplete block, which is not pooled
    const Card<float> dk(k);
    Card<uint16_t> cache((size_t) (total + 2) * dim);
    qsa_store(dk.p, cache.p, 0, 5, dim, nullptr);   // a prompt's first rows, one token, two, and the rest
    qsa_store(dk.p + (size_t) 5 * dim, cache.p, 5, 1, dim, nullptr);
    qsa_store(dk.p + (size_t) 6 * dim, cache.p, 6, 2, dim, nullptr);
    qsa_store(dk.p + (size_t) 8 * dim, cache.p, 8, total - 8, dim, nullptr);
    const std::vector<uint16_t> got = cache.down();
    bool ok = true;
    for (size_t i = 0; i < k.size(); ++i) ok = ok && got[i] == half_of(k[i]);
    for (size_t i = k.size(); i < got.size(); ++i) ok = ok && got[i] == 0xAAAA;   // the rows after them as they were
    exact(("qsa_store, " + std::to_string(total) + " keys of " + std::to_string(dim) + ": every half, in calls of 5, 1, 2 and the rest").c_str(), ok);

    Card<float> pool((size_t) blocks * dim), some((size_t) 2 * dim);
    qsa_pool(cache.p, pool.p, blocks, dim, ratio, nullptr);
    const Floats p = pool.down();
    ok = true;
    for (int b = 0; b < blocks; ++b)
        for (int i = 0; i < dim; ++i) {
            float s = float_of(got[(size_t) b * ratio * dim + i]);
            for (int j = 1; j < ratio; ++j) s += float_of(got[((size_t) b * ratio + j) * dim + i]);
            s *= 1.f / ratio;
            ok = ok && std::memcmp(&s, &p[(size_t) b * dim + i], 4) == 0;
        }
    qsa_pool(cache.p + (size_t) (blocks - 2) * ratio * dim, some.p, 2, dim, ratio, nullptr);   // the last blocks alone, as the engine adds them
    ok = ok && same(some.down().data(), &p[(size_t) (blocks - 2) * dim], (size_t) 2 * dim);
    exact(("qsa_pool, " + std::to_string(blocks) + " blocks of 4 keys of " + std::to_string(dim) + ": the host's bits, the last two alone too").c_str(), ok);
}

void gathered(std::mt19937& rng) {
    const int total = 5000, pitch = 544, rows = 3, most = 520;
    std::vector<uint8_t> all((size_t) total * pitch);
    for (uint8_t& v : all) v = (uint8_t) rng();
    std::vector<int32_t> cells((size_t) rows * most);
    for (int32_t& c : cells) c = (int32_t) (rng() % total);
    const std::vector<int> count = {most, 0, most - 7};
    const Card<uint8_t> src(all);
    const Card<int32_t> dc(cells);
    const Card<int> dn(count);
    for (const int bytes : {pitch, 32}) {   // a row's codes, and a row's few scales
        Card<uint8_t> dst((size_t) rows * most * bytes);
        qsa_gather(src.p, pitch, bytes, dc.p, most, dn.p, rows, most, dst.p, most, nullptr);
        const std::vector<uint8_t> got = dst.down();
        bool ok = true;
        for (int g = 0; g < rows; ++g)
            for (int j = 0; j < most; ++j) {
                const uint8_t* at = &got[((size_t) g * most + j) * bytes];
                if (j < count[g]) ok = ok && std::memcmp(at, &all[(size_t) cells[(size_t) g * most + j] * pitch], bytes) == 0;
                else ok = ok && std::all_of(at, at + bytes, [](uint8_t v) { return v == 0xAA; });
            }
        exact(("qsa_gather, rows of " + std::to_string(bytes) + " bytes, " + std::to_string(pitch) + " apart: each query's own, and nothing past its count").c_str(), ok);
    }
}

// A call the kernels cannot do says so, and one of no rows does nothing.
void refusals() {
    const auto says_no = [](const std::function<void()>& f) {
        try { f(); } catch (const std::exception&) { return true; }
        return false;
    };
    Card<float> f(16);
    Card<int32_t> c(4);
    Card<int> n(1);
    exact("a history other than 9 rows, and rows that are not whole words, are refused",
          says_no([&] { ple_conv(f.p, f.p, f.p, f.p, f.p, f.p, 4, 1, 3, 3, 1, nullptr); }) && says_no([&] { qsa_gather(f.p, 8, 6, c.p, 4, n.p, 1, 1, f.p, 1, nullptr); }));
    const Floats before = f.down();
    hc_norm(f.p, f.p, f.p, 4, 1, 0, EPS, nullptr), hc_lo(f.p, f.p, 4, 4, 1.f, 0, nullptr), hc_mix(f.p, f.p, f.p, 4, 1, 0, nullptr), hc_combine(f.p, f.p, 4, f.p, 4, 1, 0, nullptr);
    ple_gate(f.p, f.p, f.p, f.p, f.p, 4, 1, 0, EPS, nullptr), ple_conv_in(f.p, f.p, f.p, f.p, 4, 1, 0, EPS, nullptr), ple_conv(f.p, f.p, f.p, f.p, f.p, f.p, 4, 1, 4, 3, 0, nullptr);
    qsa_store(f.p, f.p, 0, 0, 4, nullptr), qsa_pool(f.p, f.p, 0, 4, 4, nullptr), qsa_gather(f.p, 8, 8, c.p, 4, n.p, 0, 1, f.p, 1, nullptr);
    exact("calls of no rows change nothing", same(f.down().data(), before.data(), before.size()));
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return std::printf("no card: skipped\n"), 77;
    std::mt19937 rng(9);
    for (const int rows : {1, 2, 33}) hyper(rows, rng);
    for (const int rows : {1, 2, 33}) gates(rows, rng);
    conv(1, {1}, rng);
    conv(2, {1, 1}, rng);
    conv(12, {3, 2, 1, 1, 5}, rng);
    conv(40, {9, 1, 2, 3, 25}, rng);
    keys(128, 300, rng);
    keys(64, 40, rng);
    gathered(rng);
    refusals();
    std::printf(bad ? "%d FAILED\n" : "all passed\n", bad);
    return bad ? 1 : 0;
}
