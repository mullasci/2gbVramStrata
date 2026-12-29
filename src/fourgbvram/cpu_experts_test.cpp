// src/fourgbvram/cpu_experts_test.cpp - cpu_experts() on random experts, without a model: a token's result is, bit for bit, the
// one it has in a call of its own, however many tokens the call has (a gate and up task copies the activation rows of up to four
// tokens and reads the shared ones of more), however many of them use an expert and however many threads there are.  The last line has
// a checksum of the results, to compare builds with each other.
#include "cpu_experts.hpp"

#include "strata/quant/dot.hpp"
#include "strata/quant/types.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace Q = strata::quant;
using namespace strata::fourgbvram;

namespace {

constexpr int kEmbd = 2048, kFf = 512, kExperts = 12, kUsed = 3;

// Random weights whose block scales are finite: `at` is where each block has its 16-bit scales.
std::vector<uint8_t> weights(Q::Type t, int n, int rows, std::initializer_list<size_t> at, std::mt19937& rng) {
    const Q::TypeInfo* ti = Q::type_info((int) t);
    std::vector<uint8_t> w(Q::row_bytes((int) t, n) * (size_t) rows);
    for (auto& b : w) b = (uint8_t) rng();
    for (size_t i = 0; i < w.size(); i += (size_t) ti->bytes)
        for (const size_t a : at) {
            const uint16_t h = (uint16_t) (((rng() & 1u) << 15) | ((8u + rng() % 4u) << 10) | (rng() & 0x3ffu));
            std::memcpy(w.data() + i + a, &h, 2);
        }
    return w;
}

}  // namespace

int main() {
    struct Kind {
        Q::Type gu, down;
        std::initializer_list<size_t> gu_at, down_at;
        const char* name;
    };
    const Kind kinds[] = {{Q::Type::Q4_K, Q::Type::Q4_K, {0, 2}, {0, 2}, "Q4_K"},
                          {Q::Type::IQ2_XS, Q::Type::IQ3_XXS, {0}, {0}, "IQ2_XS and IQ3_XXS"},
                          {Q::Type::Q8_0, Q::Type::Q8_0, {0}, {0}, "Q8_0"}};
    int failed = 0, values = 0;
    uint64_t sum = 0xcbf29ce484222325ull;
    for (const Kind& k : kinds) {
        std::string err;
        if (!cpu_expert_types_ok((int) k.gu, (int) k.down, kEmbd, kFf, err)) {
            std::printf("cpu_experts_test: %s skipped: %s\n", k.name, err.c_str());
            continue;
        }
        std::mt19937 rng(7u + (uint32_t) k.gu);
        std::normal_distribution<float> nd(0.f, 1.f);
        const std::vector<uint8_t> gate = weights(k.gu, kEmbd, kExperts * kFf, k.gu_at, rng), up = weights(k.gu, kEmbd, kExperts * kFf, k.gu_at, rng),
                                   down = weights(k.down, kFf, kExperts * kEmbd, k.down_at, rng);
        const size_t gu_e = gate.size() / kExperts, d_e = down.size() / kExperts;
        for (const int threads : {1, 4, 10}) {
            Workers workers(threads);
            for (const int rows : {1, 2, 3, 4, 5, 40}) {
                std::vector<float> x((size_t) rows * kEmbd), all((size_t) rows * kEmbd), one(kEmbd);
                for (float& v : x) v = nd(rng);
                std::vector<CpuExpert> e;
                for (int r = 0; r < rows; ++r)
                    for (int u = 0; u < kUsed; ++u) {   // the first of a token's is every token's: `rows` uses of one expert
                        const size_t i = u == 0 ? 0 : 1 + (size_t) (u - 1) * 5 + rng() % 5;
                        e.push_back({gate.data() + i * gu_e, up.data() + i * gu_e, down.data() + i * d_e, 0.1f + 0.2f * (float) u, r});
                    }
                cpu_experts(workers, e.data(), (int) e.size(), rows, (int) k.gu, (int) k.gu, (int) k.down, kEmbd, kFf, x.data(), 1e30f, false, all.data());
                int differ = 0, zero = 0;
                // the same with the unpacked copies (cpu_unpack()), where the type has them: experts used once or twice read those
                bool copies = false;
                for (const auto* w : {&gate, &up}) copies |= cpu_unpack(workers, &kinds, w->data(), (int) k.gu, kEmbd, kExperts * kFf);
                copies |= cpu_unpack(workers, &kinds, down.data(), (int) k.down, kFf, kExperts * kEmbd);
                if (copies) {
                    std::vector<float> again(all.size());
                    cpu_experts(workers, e.data(), (int) e.size(), rows, (int) k.gu, (int) k.gu, (int) k.down, kEmbd, kFf, x.data(), 1e30f, false, again.data());
                    for (size_t j = 0; j < all.size(); ++j) differ += std::memcmp(&all[j], &again[j], 4) != 0;
                    cpu_unpack_forget(&kinds);
                }
                for (int r = 0; r < rows; ++r) {
                    CpuExpert mine[kUsed];
                    for (int u = 0; u < kUsed; ++u) mine[u] = e[(size_t) r * kUsed + (size_t) u], mine[u].row = 0;
                    cpu_experts(workers, mine, kUsed, 1, (int) k.gu, (int) k.gu, (int) k.down, kEmbd, kFf, x.data() + (size_t) r * kEmbd, 1e30f, false, one.data());
                    for (int j = 0; j < kEmbd; ++j, ++values) {
                        differ += std::memcmp(&one[(size_t) j], &all[(size_t) r * kEmbd + (size_t) j], 4) != 0;
                        zero += one[(size_t) j] == 0.f;
                        uint32_t bits;
                        std::memcpy(&bits, &one[(size_t) j], 4);
                        sum = (sum ^ bits) * 0x100000001b3ull;
                    }
                }
                if (differ || zero > rows * kEmbd / 2) {
                    std::printf("cpu_experts_test: %s, %d tokens on %d threads: %d values are not those of a call of their own, %d are zero\n", k.name, rows, threads, differ, zero);
                    ++failed;
                }
            }
        }
    }
    std::printf("cpu_experts_test: %d values, %016llx, %s\n", values, (unsigned long long) sum, failed ? "FAIL" : "PASS");
    return failed || !values ? 1 : 0;
}
