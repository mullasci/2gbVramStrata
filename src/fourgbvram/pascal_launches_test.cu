// src/fourgbvram/pascal_launches_test.cu - the Pascal launch shapes (pascal_launches()) against the usual ones: the F32
// and BF16 products (gemv_f32, gemv_bf16, gemv_pair), the gated delta net's step (gdn_step) and the attention over a Q8_0
// cache (attend()) on random inputs, every output, state and kept state the same to the bit.  Forced on whatever the card
// (mode 2).  And the delta net's output gate, sigmoid(z) for Qwen4 (gdn_sigmoid_gate()) instead of silu(z).  --bench times both on Qwen3.6-35B-A3B's decode shapes instead.  An attention's line ends in a checksum of its
// output, to compare builds with each other.
//
// usage: fourgbvram_pascal_launches_test [--bench]   (exit 0: every output the same)
#include "strata/fourgbvram/kernels.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace strata::fourgbvram;

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

template <typename T>
T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "copy");
    return d;
}
template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "read");
    return h;
}

uint16_t bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t(u >> 16);
}

// One product both ways: gemv_f32 or gemv_bf16 (n_out2 0) or gemv_pair.  Returns the outputs that differ.
int gemv_case(const char* name, bool bf, int n_in, int n_out1, int n_out2, int rows_per_x, int rows, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const int n_out = n_out1 + n_out2;
    std::vector<float> w(size_t(n_in) * n_out), x;
    for (float& v : w) v = 0.05f * nd(rng);
    const int per = rows_per_x ? rows_per_x : n_out1;
    x.resize(size_t(rows) * (n_out1 / per) * n_in);
    for (float& v : x) v = nd(rng);
    std::vector<uint16_t> wb(w.size());
    for (size_t i = 0; i < w.size(); ++i) wb[i] = bf16(w[i]);
    float* dw = up(w);
    uint16_t* dwb = up(wb);
    float* dx = up(x);
    float *y[2] = {nullptr, nullptr};
    for (auto& p : y) {
        ck(cudaMalloc(&p, size_t(n_out) * rows * sizeof(float)), "malloc y");
        ck(cudaMemset(p, 0xff, size_t(n_out) * rows * sizeof(float)), "memset y");
    }
    for (int mode = 0; mode < 2; ++mode) {
        pascal_launches(mode ? 2 : 0);
        float* y1 = y[mode];
        float* y2 = y1 + size_t(n_out1) * rows;
        if (n_out2 == 0) {
            if (bf) gemv_bf16(dwb, dx, y1, n_in, n_out1, per, rows, nullptr);
            else gemv_f32(dw, dx, y1, n_in, n_out1, per, rows, nullptr);
        } else {
            gemv_pair(bf ? 1 : 0, bf ? (const void*) dwb : (const void*) dw,
                      bf ? (const void*) (dwb + size_t(n_in) * n_out1) : (const void*) (dw + size_t(n_in) * n_out1), dx,
                      y1, y2, n_in, n_out1, n_out2, rows, nullptr);
        }
    }
    pascal_launches(0);
    ck(cudaDeviceSynchronize(), name);
    const auto a = down(y[0], size_t(n_out) * rows), b = down(y[1], size_t(n_out) * rows);
    int diff = 0;
    for (size_t i = 0; i < a.size(); ++i) diff += std::memcmp(&a[i], &b[i], 4) != 0;
    std::printf("%s %-40s %d of %zu outputs differ\n", diff ? "FAIL" : "ok  ", name, diff, a.size());
    cudaFree(dw); cudaFree(dwb); cudaFree(dx); cudaFree(y[0]); cudaFree(y[1]);
    return diff ? 1 : 0;
}

// gdn_step both ways on the same inputs (it overwrites qkv, alpha and beta, so each way gets fresh copies).
int gdn_case(const char* name, int dim, int n_head, int k_heads, int rows, unsigned snaps, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    const size_t row_n = (2 * size_t(k_heads) + n_head) * dim, sn = size_t(n_head) * dim * dim;
    std::vector<float> qkv(row_n * rows), alpha(size_t(n_head) * rows), beta(alpha.size()), dt(n_head), a(n_head),
        s(sn), z(size_t(n_head) * dim * rows), o_norm(dim);
    for (float& v : qkv) v = nd(rng);
    for (float& v : alpha) v = nd(rng);
    for (float& v : beta) v = nd(rng);
    for (float& v : dt) v = 0.5f * nd(rng);
    for (float& v : a) v = -ud(rng);
    for (float& v : s) v = 0.1f * nd(rng);
    for (float& v : z) v = nd(rng);
    for (float& v : o_norm) v = 1.f + 0.1f * nd(rng);
    const int kept = __builtin_popcount(snaps);
    std::vector<float> got[2][3];   // state, output, kept states
    float* ddt = up(dt);
    float* da = up(a);
    float* dz = up(z);
    float* dn = up(o_norm);
    for (int mode = 0; mode < 2; ++mode) {
        float* dq = up(qkv);
        float* dal = up(alpha);
        float* dbe = up(beta);
        float* ds = up(s);
        float *out = nullptr, *snap = nullptr;
        ck(cudaMalloc(&out, size_t(n_head) * dim * rows * sizeof(float)), "malloc out");
        ck(cudaMalloc(&snap, (kept ? kept : 1) * sn * sizeof(float)), "malloc snap");
        ck(cudaMemset(snap, 0, (kept ? kept : 1) * sn * sizeof(float)), "memset snap");
        pascal_launches(mode ? 2 : 0);
        gdn_step(dq, dal, dbe, ddt, da, ds, dz, dn, out, dim, n_head, k_heads, rows, 1e-6f, nullptr,
                 kept ? snap : nullptr, sn, snaps);
        pascal_launches(0);
        ck(cudaDeviceSynchronize(), name);
        got[mode][0] = down(ds, sn);
        got[mode][1] = down(out, size_t(n_head) * dim * rows);
        got[mode][2] = down(snap, (kept ? kept : 1) * sn);
        cudaFree(dq); cudaFree(dal); cudaFree(dbe); cudaFree(ds); cudaFree(out); cudaFree(snap);
    }
    cudaFree(ddt); cudaFree(da); cudaFree(dz); cudaFree(dn);
    int diff = 0;
    for (int k = 0; k < 3; ++k)
        for (size_t i = 0; i < got[0][k].size(); ++i) diff += std::memcmp(&got[0][k][i], &got[1][k][i], 4) != 0;
    std::printf("%s %-40s %d values differ (state, output, kept states)\n", diff ? "FAIL" : "ok  ", name, diff);
    return diff ? 1 : 0;
}

// gdn_step with Qwen4's gate against Qwen3.6's on the same inputs, both ways: the state is the same bits, and an output times its z is
// the other's, as silu(z) = z * sigmoid(z).
int gate_case(const char* name, int dim, int n_head, int k_heads, int rows, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t row_n = (2 * size_t(k_heads) + n_head) * dim, sn = size_t(n_head) * dim * dim, on = size_t(n_head) * dim * rows;
    const auto some = [&](size_t n, float dev, float mean = 0.f) {
        std::vector<float> v(n);
        for (float& x : v) x = mean + dev * nd(rng);
        return v;
    };
    const std::vector<float> qkv = some(row_n * rows, 1.f), alpha = some(size_t(n_head) * rows, 1.f), beta = some(alpha.size(), 1.f), dt = some(n_head, .5f),
                             a = some(n_head, .1f, -.5f), s = some(sn, .1f), z = some(on, 3.f), o_norm = some(dim, .1f, 1.f);
    float *ddt = up(dt), *da = up(a), *dz = up(z), *dn = up(o_norm);
    int far = 0, states = 0, alike = 0;
    for (int mode = 0; mode < 2; ++mode) {
        std::vector<float> out[2], state[2];
        for (int sig = 0; sig < 2; ++sig) {
            float *dq = up(qkv), *dal = up(alpha), *dbe = up(beta), *ds = up(s), *dout = nullptr;
            ck(cudaMalloc(&dout, on * sizeof(float)), "malloc out");
            pascal_launches(mode ? 2 : 0);
            gdn_sigmoid_gate(sig);
            gdn_step(dq, dal, dbe, ddt, da, ds, dz, dn, dout, dim, n_head, k_heads, rows, 1e-6f, nullptr);
            gdn_sigmoid_gate(false);
            pascal_launches(0);
            ck(cudaDeviceSynchronize(), name);
            out[sig] = down(dout, on);
            state[sig] = down(ds, sn);
            for (float* p : {dq, dal, dbe, ds, dout}) cudaFree(p);
        }
        states += std::memcmp(state[0].data(), state[1].data(), sn * sizeof(float)) != 0;
        for (size_t i = 0; i < on; ++i) {
            const double silu = out[0][i], want = (double) out[1][i] * z[i];
            far += !(std::abs(silu - want) <= 4e-7 * std::abs(want));   // three or four roundings
            alike += out[0][i] == out[1][i];
        }
    }
    cudaFree(ddt); cudaFree(da); cudaFree(dz); cudaFree(dn);
    const bool bad = far || states || size_t(alike) > on / 100;
    std::printf("%s %-40s %d outputs off, %d states differ\n", bad ? "FAIL" : "ok  ", name, far, states);
    return bad;
}

// --bench: each way's time a call on Qwen3.6's decode shapes, the weights or state in turn among copies past L2.
int bench() {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    struct G { const char* name; int n_in, n1, n2, rows; };
    const G gs[] = {{"router F32 2048x256", 2048, 256, 0, 1}, {"router F32 2048x256, 2 tokens", 2048, 256, 0, 2},
                    {"shared expert gate F32 2048x1", 2048, 1, 0, 1}, {"alpha+beta F32 2048x(32+32)", 2048, 32, 32, 1},
                    {"alpha+beta F32 2048x(32+32), 2 tokens", 2048, 32, 32, 2}};
    constexpr int COP = 8, N = 300;
    for (const G& g : gs) {
        const size_t wn = size_t(g.n_in) * (g.n1 + g.n2);
        std::vector<float> w(wn * COP), x(size_t(g.n_in) * g.rows);
        for (float& v : w) v = 0.05f * nd(rng);
        for (float& v : x) v = nd(rng);
        float* dw = up(w);
        float* dx = up(x);
        float* dy = nullptr;
        ck(cudaMalloc(&dy, size_t(g.n1 + g.n2) * g.rows * sizeof(float)), "malloc");
        double us[2];
        for (int mode = 0; mode < 2; ++mode) {
            pascal_launches(mode ? 2 : 0);
            auto go = [&](int i) {
                const float* w1 = dw + wn * (i % COP);
                if (g.n2) gemv_pair(0, w1, w1 + size_t(g.n_in) * g.n1, dx, dy, dy + g.n1 * g.rows, g.n_in, g.n1, g.n2, g.rows, nullptr);
                else gemv_f32(w1, dx, dy, g.n_in, g.n1, g.n1, g.rows, nullptr);
            };
            for (int i = 0; i < 10; ++i) go(i);
            cudaEventRecord(e0);
            for (int i = 0; i < N; ++i) go(i);
            cudaEventRecord(e1);
            ck(cudaEventSynchronize(e1), "bench");
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            us[mode] = 1000.0 * ms / N;
        }
        pascal_launches(0);
        std::printf("BENCH %-40s usual %7.1f us | pascal %7.1f us %5.1f GB/s | %.2fx\n", g.name, us[0], us[1],
                    wn * 4 / (us[1] * 1e3), us[0] / us[1]);
        cudaFree(dw); cudaFree(dx); cudaFree(dy);
    }
    // the delta net's state update and its three small launches, one token, Qwen3.6's 32 heads of 128
    const int dim = 128, nh = 32, kh = 16;
    const size_t row_n = (2 * size_t(kh) + nh) * dim, sn = size_t(nh) * dim * dim;
    for (int rows = 1; rows <= 2; ++rows)
        for (unsigned snaps = 0; snaps <= 1; ++snaps) {
            std::vector<float> qkv(row_n * rows), ab(size_t(nh) * rows), s(sn * COP), z(size_t(nh) * dim * rows),
                on(dim, 1.f), dt(nh, 0.f), a(nh, -0.5f);
            for (float& v : qkv) v = nd(rng);
            for (float& v : ab) v = nd(rng);
            for (float& v : s) v = 0.1f * nd(rng);
            for (float& v : z) v = nd(rng);
            float *dq = up(qkv), *dal = up(ab), *dbe = up(ab), *ds = up(s), *dz = up(z), *dn = up(on), *ddt = up(dt),
                  *da = up(a), *out = nullptr, *snap = nullptr;
            ck(cudaMalloc(&out, size_t(nh) * dim * rows * sizeof(float)), "malloc");
            ck(cudaMalloc(&snap, sn * COP * sizeof(float)), "malloc");
            double us[2];
            for (int mode = 0; mode < 2; ++mode) {
                pascal_launches(mode ? 2 : 0);
                auto go = [&](int i) {
                    gdn_step(dq, dal, dbe, ddt, da, ds + sn * (i % COP), dz, dn, out, dim, nh, kh, rows, 1e-6f, nullptr,
                             snaps ? snap + sn * (i % COP) : nullptr, sn, snaps);
                };
                for (int i = 0; i < 10; ++i) go(i);
                cudaEventRecord(e0);
                for (int i = 0; i < N; ++i) go(i);
                cudaEventRecord(e1);
                ck(cudaEventSynchronize(e1), "bench");
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                us[mode] = 1000.0 * ms / N;
            }
            pascal_launches(0);
            char name[96];
            std::snprintf(name, sizeof name, "gdn_step 32x128, %d token%s%s", rows, rows > 1 ? "s" : "",
                          snaps ? ", state kept" : "");
            std::printf("BENCH %-40s usual %7.1f us | pascal %7.1f us | %.2fx\n", name, us[0], us[1], us[0] / us[1]);
            for (float* p : {dq, dal, dbe, ds, dz, dn, ddt, da, out, snap}) cudaFree(p);
        }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return 0;
}

// attend() of `rows` tokens from pos over a Q8_0 cache, heads of dim values, both ways; each token alone too, which must be
// the same bits as beside the others.  ring: the cache is a ring of that many rows and the attention a window of as many.
int attend_case(const char* name, int dim, int n_head, int kv_heads, int64_t pos, int rows, int ring, std::mt19937& rng) {
    const int chunk = 8;
    const size_t cache = ring > 0 ? (size_t) ring : (size_t) pos + rows, wide = (size_t) kv_heads * dim, n = (size_t) rows * n_head * dim;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<int8_t> kc(cache * wide), vc(kc.size());
    std::vector<uint16_t> ks(cache * wide / 32), vs(ks.size());
    std::vector<float> q(n);
    for (int8_t& v : kc) v = (int8_t) (int(rng() % 255) - 127);
    for (int8_t& v : vc) v = (int8_t) (int(rng() % 255) - 127);
    for (uint16_t& v : ks) v = (uint16_t) (0x1c00 + rng() % 0x400);   // halves of 0.004 to 0.008
    for (uint16_t& v : vs) v = (uint16_t) (0x1c00 + rng() % 0x400);
    for (float& v : q) v = nd(rng);
    int8_t *dkc = up(kc), *dvc = up(vc);
    uint16_t *dks = up(ks), *dvs = up(vs);
    float *dq = up(q), *score = nullptr, *out = nullptr, *ml = nullptr;
    ck(cudaMalloc(&score, (size_t) chunk * n_head * (pos + rows) * sizeof(float)), "malloc");
    ck(cudaMalloc(&out, n * sizeof(float)), "malloc");
    ck(cudaMalloc(&ml, (size_t) rows * n_head * 2 * sizeof(float)), "malloc");
    const auto run = [&](int mode, int first, int count) {
        pascal_launches(mode);
        attend(dq + (size_t) first * n_head * dim, nullptr, nullptr, pos + first, count, score, chunk, out, dim, n_head, kv_heads,
               0.0625f, nullptr, ring, ring, false, nullptr, 0, 0, Kvq8{dkc, dks, 0}, Kvq8{dvc, dvs, 0}, nullptr, 0, ml);
        pascal_launches(0);
        std::vector<float> h = down(out, (size_t) count * n_head * dim), m = down(ml, (size_t) count * n_head * 2);
        h.insert(h.end(), m.begin(), m.end());
        return h;
    };
    const std::vector<float> a = run(0, 0, rows), b = run(2, 0, rows);
    size_t diff = 0, alone = 0;
    for (size_t i = 0; i < a.size(); ++i) diff += std::memcmp(&a[i], &b[i], 4) != 0;
    for (int t = 0; t < rows; ++t) {
        const std::vector<float> one = run(2, t, 1);
        alone += std::memcmp(one.data(), b.data() + (size_t) t * n_head * dim, (size_t) n_head * dim * 4) != 0;
    }
    uint64_t sum = 0xcbf29ce484222325ull;
    for (float v : b) {
        uint32_t u;
        std::memcpy(&u, &v, 4);
        sum = (sum ^ u) * 0x100000001b3ull;
    }
    for (void* p : {(void*) dkc, (void*) dvc, (void*) dks, (void*) dvs, (void*) dq, (void*) score, (void*) out, (void*) ml}) cudaFree(p);
    std::printf("%s %s: %zu of %zu differ, %zu tokens differ alone, %016llx\n", diff || alone ? "FAIL" : "ok  ", name, diff, a.size(), alone,
                (unsigned long long) sum);
    return diff || alone ? 1 : 0;
}

// A piece of 4,096 rows, as a streamed cache's (Qwen35::attn_stream()): a pass over 120,000 positions is 30 of them.
void attend_bench() {
    const int dim = 256, n_head = 16, kv_heads = 2, keys = 4096;
    std::vector<int8_t> c((size_t) keys * kv_heads * dim, 3);
    std::vector<uint16_t> s(c.size() / 32, 0x1c00);
    std::vector<float> q((size_t) 2 * n_head * dim, 0.5f);
    int8_t* dc = up(c);
    uint16_t* ds = up(s);
    float *dq = up(q), *score = nullptr, *out = nullptr;
    ck(cudaMalloc(&score, (size_t) 8 * n_head * keys * sizeof(float)), "malloc");
    ck(cudaMalloc(&out, q.size() * sizeof(float)), "malloc");
    for (const int rows : {1, 2})
        for (const int mode : {0, 2}) {
            pascal_launches(mode);
            const auto go = [&](int times) {
                for (int i = 0; i < times; ++i)
                    attend(dq, nullptr, nullptr, keys - rows, rows, score, 8, out, dim, n_head, kv_heads, 0.0625f, nullptr, 0, 0,
                           true, nullptr, 0, 0, Kvq8{dc, ds, 0}, Kvq8{dc, ds, 0});
                ck(cudaDeviceSynchronize(), "sync");
            };
            go(rows == 1 && mode == 0 ? 3000 : 20);   // a second for the card's clock to come up, first
            const auto t0 = std::chrono::steady_clock::now();
            go(300);
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 300;
            std::printf("attend 4096 rows, %d token%s, %s: %6.0f us; 120,000 positions %5.1f ms a layer\n", rows, rows > 1 ? "s" : " ",
                        mode ? "Pascal" : "usual ", us, us * 30 / 1e3);
        }
    pascal_launches(0);
    for (void* p : {(void*) dc, (void*) ds, (void*) dq, (void*) score, (void*) out}) cudaFree(p);
}

}  // namespace

int main(int argc, char** argv) {
    int dev = 0;
    cudaDeviceProp prop{};
    if (!ck(cudaGetDevice(&dev), "device") || !ck(cudaGetDeviceProperties(&prop, dev), "properties")) return 1;
    std::printf("fourgbvram_pascal_launches_test on %s (compute capability %d.%d)\n", prop.name, prop.major, prop.minor);
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) return attend_bench(), bench();
    std::mt19937 rng(11);
    int bad = 0;
    bad += attend_case("attend q8 16x256, groups of 8, 4,096 rows, 1 token", 256, 16, 2, 4095, 1, 0, rng);
    bad += attend_case("attend q8 16x256, groups of 8, 4,097 rows, 2 tokens", 256, 16, 2, 4095, 2, 0, rng);
    bad += attend_case("attend q8 16x256, groups of 8, 2,051 rows, 3 tokens", 256, 16, 2, 2048, 3, 0, rng);
    bad += attend_case("attend q8 16x256, groups of 8, 37 rows, 4 tokens", 256, 16, 2, 33, 4, 0, rng);
    bad += attend_case("attend q8 16x256, groups of 8, a ring of 512, 2 tokens", 256, 16, 2, 1700, 2, 512, rng);
    bad += attend_case("attend q8 8x256, groups of 4, 900 rows, 2 tokens", 256, 8, 2, 898, 2, 0, rng);
    bad += attend_case("attend q8 32x128, groups of 4, 900 rows, 3 tokens", 128, 32, 8, 897, 3, 0, rng);
    // sum_threads(n_in) / 32 warps a block: 4 (n_in to 512), 8 (to 1024), 16 (to 2048), 32 (to 4096)
    bad += gemv_case("F32 2048x256 (router)", false, 2048, 256, 0, 0, 1, rng);
    bad += gemv_case("F32 2048x256, 2 tokens", false, 2048, 256, 0, 0, 2, rng);
    bad += gemv_case("F32 2048x256, 16 tokens", false, 2048, 256, 0, 0, 16, rng);
    bad += gemv_case("F32 2048x1", false, 2048, 1, 0, 0, 1, rng);
    bad += gemv_case("F32 128x40, 3 tokens", false, 128, 40, 0, 0, 3, rng);
    bad += gemv_case("F32 1000x77 (a thread short of terms)", false, 1000, 77, 0, 0, 1, rng);
    bad += gemv_case("F32 3000x33, 5 tokens", false, 3000, 33, 0, 0, 5, rng);
    bad += gemv_case("F32 4096x64", false, 4096, 64, 0, 0, 1, rng);
    bad += gemv_case("F32 512x64, rows_per_x 16, 3 tokens", false, 512, 64, 0, 16, 3, rng);
    bad += gemv_case("BF16 2048x96, 2 tokens", true, 2048, 96, 0, 0, 2, rng);
    bad += gemv_case("pair F32 2048x(32+32) (alpha, beta)", false, 2048, 32, 32, 0, 1, rng);
    bad += gemv_case("pair F32 2048x(32+32), 2 tokens", false, 2048, 32, 32, 0, 2, rng);
    bad += gemv_case("pair F32 2048x(256+256) (two routers)", false, 2048, 256, 256, 0, 1, rng);
    bad += gemv_case("pair BF16 700x(20+9), 4 tokens", true, 700, 20, 9, 0, 4, rng);
    bad += gemv_case("F32 5000x8 (past the shapes: usual kernels)", false, 5000, 8, 0, 0, 1, rng);
    bad += gemv_case("F32 2048x16, 17 tokens (past GEMV_ROWS)", false, 2048, 16, 0, 0, 17, rng);
    bad += gdn_case("gdn 32x128, 1 token", 128, 32, 16, 1, 0u, rng);
    bad += gdn_case("gdn 32x128, 1 token, state kept", 128, 32, 16, 1, 1u, rng);
    bad += gdn_case("gdn 32x128, 2 tokens, first kept", 128, 32, 16, 2, 1u, rng);
    bad += gdn_case("gdn 32x128, 5 tokens, 1st 3rd 5th kept", 128, 32, 16, 5, 0x15u, rng);
    bad += gdn_case("gdn 8x64 (usual kernels)", 64, 8, 4, 2, 1u, rng);
    bad += gate_case("gdn 32x128, Qwen4's gate, 1 token", 128, 32, 16, 1, rng);
    bad += gate_case("gdn 32x128, Qwen4's gate, 3 tokens", 128, 32, 16, 3, rng);
    bad += gate_case("gdn 32x128, Qwen4's gate, 40 tokens", 128, 32, 16, 40, rng);
    bad += gate_case("gdn 8x64 (usual kernels), Qwen4's gate", 64, 8, 4, 2, rng);
    if (pascal_launches() != 0) {
        ++bad;
        std::printf("FAIL pascal_launches(0) left them on\n");
    }
    std::printf(bad ? "fourgbvram_pascal_launches_test: %d FAILED\n" : "fourgbvram_pascal_launches_test: all passed\n", bad);
    return bad ? 1 : 0;
}
