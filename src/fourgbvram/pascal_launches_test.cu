// src/fourgbvram/pascal_launches_test.cu - the Pascal launch shapes (pascal_launches()) against the usual ones: the F32
// and BF16 products (gemv_f32, gemv_bf16, gemv_pair) and the gated delta net's step (gdn_step) on random inputs, every
// output, state and kept state the same to the bit.  Forced on whatever the card (mode 2).  --bench times both on
// Qwen3.6-35B-A3B's decode shapes instead.
//
// usage: fourgbvram_pascal_launches_test [--bench]   (exit 0: every output the same)
#include "strata/fourgbvram/kernels.hpp"

#include <cuda_runtime.h>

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

}  // namespace

int main(int argc, char** argv) {
    int dev = 0;
    cudaDeviceProp prop{};
    if (!ck(cudaGetDevice(&dev), "device") || !ck(cudaGetDeviceProperties(&prop, dev), "properties")) return 1;
    std::printf("fourgbvram_pascal_launches_test on %s (compute capability %d.%d)\n", prop.name, prop.major, prop.minor);
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) return bench();
    std::mt19937 rng(11);
    int bad = 0;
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
    if (pascal_launches() != 0) {
        ++bad;
        std::printf("FAIL pascal_launches(0) left them on\n");
    }
    std::printf(bad ? "fourgbvram_pascal_launches_test: %d FAILED\n" : "fourgbvram_pascal_launches_test: all passed\n", bad);
    return bad ? 1 : 0;
}
