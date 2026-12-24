// src/fourgbvram/qsa_test.cu - Qwen4's indexer on the card against the same work on the host: the scores to the bit, for a
// query alone and among others, with the block keys on the card and in pinned RAM; the blocks picked, ties too; and the
// cache rows gathered from the ring and from the host copy.
//
// usage: fourgbvram_qsa_test [--bench]   (exit 0: everything the same; --bench times qsa_score() instead)
#include "strata/fourgbvram/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace strata::fourgbvram;

constexpr int kHeads = 4, kRatio = 4, kBudget = 512;
int bad = 0;

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
}
template <typename T>
T* card(size_t n) {
    T* d = nullptr;
    ck(cudaMalloc(&d, n * sizeof(T)), "malloc");
    return d;
}
template <typename T>
T* up(const std::vector<T>& h, bool pinned = false) {
    T* d = nullptr;
    if (!pinned) d = card<T>(h.size());
    else ck(cudaMallocHost((void**) &d, h.size() * sizeof(T)), "pinned");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), pinned ? cudaMemcpyHostToHost : cudaMemcpyHostToDevice), "copy");
    return d;
}
template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaDeviceSynchronize(), "sync");
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "read");
    return h;
}
void say(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "same  " : "DIFFER", what);
    bad += !ok;
}

// qsa_score_kernel's sums: a lane's products one after the other, the lanes in pairs, the heads in turn.
float score_of(const float* q, const float* k, int dim) {
    float total = 0.f;
    for (int h = 0; h < kHeads; ++h) {
        float x[32], y[32];
        for (int l = 0; l < 32; ++l) {
            x[l] = 0.f;
            for (int i = l; i < dim; i += 32) x[l] = std::fmaf(q[h * dim + i], k[i], x[l]);
        }
        for (int o = 16; o > 0; o >>= 1) {
            for (int l = 0; l < 32; ++l) y[l] = x[l] + x[l ^ o];
            std::copy(y, y + 32, x);
        }
        total += std::fmaxf(x[0], 0.f);
    }
    return total;
}

void scores(int dim, int blocks, int rows, bool pinned, std::mt19937& rng) {
    std::normal_distribution<float> nd;
    std::vector<float> q((size_t) rows * kHeads * dim), k((size_t) blocks * dim);
    for (float& v : q) v = nd(rng);
    for (float& v : k) v = nd(rng);
    for (int b = 0; b < blocks; b += 7) std::fill_n(k.begin() + (ptrdiff_t) b * dim, dim, 0.f);   // equal scores
    float *dq = up(q), *dk = up(k, pinned), *ds = card<float>((size_t) rows * blocks), *da = card<float>(blocks);
    qsa_score(dq, dk, ds, kHeads, dim, rows, blocks, blocks, nullptr);
    const std::vector<float> got = down(ds, (size_t) rows * blocks);
    bool host = true, alone = true;
    for (int t = 0; t < rows; ++t) {
        for (int b = 0; b < blocks; ++b) {
            const float want = score_of(&q[(size_t) t * kHeads * dim], &k[(size_t) b * dim], dim);
            host = host && std::memcmp(&want, &got[(size_t) t * blocks + b], 4) == 0;
        }
        qsa_score(dq + (size_t) t * kHeads * dim, dk, da, kHeads, dim, 1, blocks, blocks, nullptr);
        alone = alone && std::memcmp(down(da, blocks).data(), &got[(size_t) t * blocks], (size_t) blocks * 4) == 0;
    }
    char what[160];
    std::snprintf(what, sizeof what, "scores: %d queries, %d blocks, keys of %d values %s: the host's bits %s, alone %s", rows, blocks, dim,
                  pinned ? "in pinned RAM" : "on the card", host ? "yes" : "NO", alone ? "yes" : "NO");
    say(host && alone, what);

    // the picks from these scores, the last query's position the last one the blocks cover
    const int64_t pos = (int64_t) blocks * kRatio - rows + 2;   // some queries inside an incomplete block
    const int cells = (kBudget + 1) * kRatio;
    int32_t* dc = card<int32_t>((size_t) rows * cells);
    int* dn = card<int>(rows);
    qsa_select(ds, blocks, pos, rows, kBudget, kRatio, dc, cells, dn, nullptr);
    const std::vector<int32_t> c = down(dc, (size_t) rows * cells);
    const std::vector<int> n = down(dn, rows);
    bool picks = true;
    for (int t = 0; t < rows; ++t) {
        const int64_t p = pos + t;
        const int seen = std::min<int>(blocks, (int) ((p + 1) / kRatio));
        std::vector<int> order(seen);
        std::iota(order.begin(), order.end(), 0);
        const float* s = &got[(size_t) t * blocks];
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return s[a] > s[b]; });
        order.resize(std::min(seen, kBudget));
        std::sort(order.begin(), order.end());
        std::vector<int32_t> want;
        for (int b : order)
            for (int j = 0; j < kRatio; ++j) want.push_back(b * kRatio + j);
        for (int64_t x = (int64_t) ((p + 1) / kRatio) * kRatio; x <= p; ++x) want.push_back((int32_t) x);
        picks = picks && n[t] == (int) want.size() && std::equal(want.begin(), want.end(), &c[(size_t) t * cells]);
    }
    say(picks, "picks: the best 512 blocks of each query, the earlier of equal ones, and its own incomplete block");
    for (void* p : {(void*) dq, (void*) ds, (void*) da, (void*) dc, (void*) dn}) cudaFree(p);
    if (pinned) cudaFreeHost(dk);
    else cudaFree(dk);
}

void gathers(std::mt19937& rng) {
    const int total = 6000, ring = 1024, bytes = 544, rows = 3, most = 700;
    std::vector<uint8_t> all((size_t) total * bytes), hot((size_t) ring * bytes);
    for (uint8_t& v : all) v = (uint8_t) rng();
    const int64_t lo = total - ring;   // the ring has the last rows; the host copy's of them are made wrong
    std::vector<uint8_t> cold = all;
    for (int64_t r = lo; r < total; ++r) {
        std::copy_n(&all[(size_t) r * bytes], bytes, &hot[(size_t) (r % ring) * bytes]);
        std::fill_n(&cold[(size_t) r * bytes], bytes, (uint8_t) 0);
    }
    std::vector<int32_t> cells((size_t) rows * most);
    for (int32_t& c : cells) c = (int32_t) (rng() % total);
    const std::vector<int> count = {most, 1, most - 9};
    uint8_t *dh = up(hot), *hc = up(cold, true), *dst = card<uint8_t>((size_t) rows * most * bytes);
    int32_t* dc = up(cells);
    int* dn = up(count);
    qsa_gather_ring(dh, ring, hc, lo, bytes, bytes, dc, most, dn, rows, most, dst, most, nullptr);
    const std::vector<uint8_t> got = down(dst, (size_t) rows * most * bytes);
    bool ok = true;
    for (int g = 0; g < rows; ++g)
        for (int j = 0; j < count[g]; ++j)
            ok = ok && std::memcmp(&got[((size_t) g * most + j) * bytes], &all[(size_t) cells[(size_t) g * most + j] * bytes], bytes) == 0;
    say(ok, "rows: from the ring and from the host copy");
    for (void* p : {(void*) dh, (void*) dst, (void*) dc, (void*) dn}) cudaFree(p);
    cudaFreeHost(hc);
}

void bench() {
    std::mt19937 rng(3);
    std::normal_distribution<float> nd;
    const int dim = 128, blocks = 30000;
    std::vector<float> q((size_t) 16 * kHeads * dim), k((size_t) blocks * dim);
    for (float& v : q) v = nd(rng);
    for (float& v : k) v = nd(rng);
    float *dq = up(q), *ds = card<float>((size_t) 16 * blocks);
    for (const bool pinned : {false, true}) {
        float* dk = up(k, pinned);
        for (const int rows : {1, 2, 4, 16}) {
            for (int i = 0; i < 5; ++i) qsa_score(dq, dk, ds, kHeads, dim, rows, blocks, blocks, nullptr);
            ck(cudaDeviceSynchronize(), "sync");
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 50; ++i) qsa_score(dq, dk, ds, kHeads, dim, rows, blocks, blocks, nullptr);
            ck(cudaDeviceSynchronize(), "sync");
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 50;
            std::printf("%2d queries, %d blocks %s: %7.0f us, %5.1f GB/s of keys\n", rows, blocks, pinned ? "in pinned RAM" : "on the card  ",
                        us, (double) blocks * dim * 4 / us / 1e3);
        }
        if (pinned) cudaFreeHost(dk);
        else cudaFree(dk);
    }
}

}   // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) return bench(), 0;
    std::mt19937 rng(5);
    scores(128, 3003, 1, true, rng);
    scores(128, 3003, 2, true, rng);
    scores(128, 3003, 21, true, rng);
    scores(128, 700, 16, false, rng);
    scores(64, 900, 17, false, rng);
    gathers(rng);
    std::printf(bad ? "%d DIFFER\n" : "every one the same\n", bad);
    return bad ? 1 : 0;
}
