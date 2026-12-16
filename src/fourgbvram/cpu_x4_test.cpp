// src/fourgbvram/cpu_x4_test.cpp - the four-row dot products cpu_experts() takes (cpu_dot_x4) give, bit for bit, the one-row
// products they stand in for: random weight rows with real scales against activation rows quantized by the layer's own
// quantizer, several row lengths.  Every other four-row kernel the layer lists for the type (dot_x4_kernels(), the ones this CPU
// runs) is checked the same way, and so are the products of the layer's unpacked rows (unpack_rows(): IQ2_XS, IQ3_XXS), one
// row and four rows a call, against the one-row kernel on the packed rows.  Exit 0 = pass (a type this CPU has no four-row kernel for is skipped), 1 = a value differs or a
// four-row kernel has a type this test does not know how to fill.
#include "cpu_experts.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/types.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace Q = strata::quant;

namespace {

// a finite half in +/- [2^-7, 2): a block scale
uint16_t scale_half(std::mt19937& rng) {
    return (uint16_t) (((rng() & 1u) << 15) | ((8u + rng() % 8u) << 10) | (rng() & 0x3ffu));
}

// Random bytes, then each block's scale fields made finite: where they sit in each type's block.
bool fill(Q::Type t, std::vector<uint8_t>& w, int blocks, std::mt19937& rng) {
    for (auto& b : w) b = (uint8_t) rng();
    const Q::TypeInfo* ti = Q::type_info((int) t);
    for (int i = 0; i < blocks; ++i) {
        uint8_t* b = w.data() + (size_t) i * ti->bytes;
        auto put = [&](size_t at) { const uint16_t h = scale_half(rng); std::memcpy(b + at, &h, 2); };
        switch (t) {
            case Q::Type::Q4_0: case Q::Type::Q8_0: case Q::Type::IQ4_XS: case Q::Type::IQ3_XXS: case Q::Type::IQ2_XS: put(0); break;
            case Q::Type::Q4_K: case Q::Type::Q5_K: put(0); put(2); break;
            case Q::Type::Q6_K: put(208); break;
            case Q::Type::MXFP4: b[0] = (uint8_t) (118 + rng() % 18); break;
            default: return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    const Q::Type types[] = {Q::Type::Q4_0, Q::Type::Q8_0, Q::Type::MXFP4, Q::Type::Q4_K, Q::Type::Q5_K,
                             Q::Type::Q6_K, Q::Type::IQ4_XS, Q::Type::IQ3_XXS, Q::Type::IQ4_NL, Q::Type::Q3_K,
                             Q::Type::Q2_K, Q::Type::IQ2_S, Q::Type::IQ3_S, Q::Type::NVFP4, Q::Type::IQ2_XS};
    int failed = 0, checked = 0;
    for (const Q::Type t : types) {
        const strata::fourgbvram::CpuDotX4 k = strata::fourgbvram::cpu_dot_x4((int) t);
        const Q::TypeInfo* ti = Q::type_info((int) t);
        if (k.four == nullptr) {
            std::printf("cpu_x4_test: %-8s one row at a time\n", ti->name);
            continue;
        }
        const Q::ActKernel* act = Q::act_kernel(ti->act, Q::default_arith());
        // the engine's four-row kernel first, then the layer's others for the type
        struct Four {
            Q::DotX4Fn fn;
            const char* name;
        };
        std::vector<Four> fours = {{k.four, "the engine's"}};
        const Q::DotX4Kernel* listed[16];
        const int n_listed = Q::dot_x4_kernels(t, Q::default_arith(), listed, 16);
        for (int i = 0; i < n_listed; ++i)
            if (listed[i]->fn != k.four && Q::isa_ok(listed[i]->isa)) fours.push_back({listed[i]->fn, listed[i]->name});
        for (const Four& f : fours) {
            std::mt19937 rng(0x5eedu + (uint32_t) t);
            std::normal_distribution<float> nd(0.f, 1.f);
            int differ = 0, values = 0;
            for (const int n : {256, 512, 1024, 2048, 2304, 4096}) {
                const int blocks = n / ti->blck;
                const size_t row = Q::row_bytes((int) t, n);
                std::vector<uint8_t> w(4 * row), a(Q::row_bytes((int) ti->act, n));
                std::vector<float> x((size_t) n);
                for (int trial = 0; trial < 64; ++trial) {
                    if (!fill(t, w, 4 * blocks, rng)) {
                        std::printf("cpu_x4_test: %s has a four-row kernel; fill() does not know its blocks\n", ti->name);
                        return 1;
                    }
                    for (auto& v : x) v = nd(rng) * (trial % 4 == 0 ? 8.f : 1.f);
                    act->fn(x.data(), a.data(), n);
                    float four[4], one[4];
                    f.fn(n, four, w.data(), row, a.data());
                    for (int r = 0; r < 4; ++r) k.one(n, one + r, w.data() + (size_t) r * row, a.data());
                    for (int r = 0; r < 4; ++r, ++values) differ += std::memcmp(four + r, one + r, sizeof(float)) != 0;
                }
            }
            ++checked;
            failed += differ != 0;
            std::printf("cpu_x4_test: %-8s four rows a call (%s): %d of %d values differ from the one-row kernel\n", ti->name,
                        f.name, differ, values);
        }
    }
    // the unpacked rows' products, against dot_kernel() on the packed rows
    for (const Q::Type t : {Q::Type::IQ2_XS, Q::Type::IQ3_XXS}) {
        const Q::TypeInfo* ti = Q::type_info((int) t);
        const Q::DotKernel* one = Q::dot_kernel(t, Q::default_arith());
        const Q::UnpackedKernels uk = Q::unpacked_kernels(t, Q::default_arith());
        if (!one || !uk.dot) {
            std::printf("cpu_x4_test: %-8s no unpacked rows on this CPU\n", ti->name);
            continue;
        }
        const Q::ActKernel* act = Q::act_kernel(ti->act, Q::default_arith());
        std::mt19937 rng(0xabcu + (uint32_t) t);
        std::normal_distribution<float> nd(0.f, 1.f);
        int differ = 0, values = 0;
        for (const int n : {256, 512, 1024, 2048, 2304, 4096}) {
            const int blocks = n / ti->blck;
            const size_t row = Q::row_bytes((int) t, n), urow = Q::unpacked_row_bytes(t, n);
            std::vector<uint8_t> w(4 * row), uw(4 * urow), a(Q::row_bytes((int) ti->act, n));
            std::vector<float> x((size_t) n);
            for (int trial = 0; trial < 64; ++trial) {
                fill(t, w, 4 * blocks, rng);
                if (!Q::unpack_rows(t, n, w.data(), uw.data(), 4)) {
                    std::printf("cpu_x4_test: %s: unpack_rows failed\n", ti->name);
                    return 1;
                }
                for (auto& v : x) v = nd(rng) * (trial % 4 == 0 ? 8.f : 1.f);
                act->fn(x.data(), a.data(), n);
                float want[4], got[4], four[4];
                for (int r = 0; r < 4; ++r) {
                    one->fn(n, want + r, w.data() + (size_t) r * row, a.data());
                    uk.dot(n, got + r, uw.data() + (size_t) r * urow, a.data());
                }
                if (uk.x4) uk.x4(n, four, uw.data(), urow, a.data());
                for (int r = 0; r < 4; ++r, ++values) {
                    differ += std::memcmp(want + r, got + r, sizeof(float)) != 0;
                    if (uk.x4) differ += std::memcmp(want + r, four + r, sizeof(float)) != 0;
                }
            }
        }
        ++checked;
        failed += differ != 0;
        std::printf("cpu_x4_test: %-8s unpacked rows (%s): %d of %d values differ from the one-row kernel on the packed rows\n",
                    ti->name, uk.x4 ? "one row and four rows a call" : "one row a call", differ, values);
    }
    std::printf("cpu_x4_test: %d kernels checked, %s\n", checked, failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}
