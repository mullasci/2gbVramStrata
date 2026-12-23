// convert.cpp - rows of a quantized matrix in another type, for q4parts.py (a shared library, called through ctypes):
//   floats as ggml's dequantize_row_*, then F32 (type 0) as they are or Q5_K (13) by the reference quantizer, which is
//   what strata-fourgbvram does to a matrix with --dense-type q5_k when it loads the model.
//   g++ -O2 -std=c++20 -shared -fPIC -pthread -I ~/2gbvram/rf/src/include convert.cpp ~/2gbvram/rf/src/src/quant/{act_ref,dequant,types}.cpp -o convert.so
#include "strata/quant/act.hpp"
#include "strata/quant/dequant.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

extern "C" int convert_rows(int from, int to, const uint8_t* src, uint8_t* dst, int64_t n_in, int64_t rows, int64_t src_row,
                            int64_t dst_row) {
    std::atomic<int64_t> next{0};
    std::atomic<int> bad{0};
    const auto work = [&] {
        std::vector<float> f((size_t) n_in);
        for (int64_t a; (a = next.fetch_add(64)) < rows;)
            for (int64_t r = a; r < std::min(rows, a + 64); ++r) {
                if (!strata::quant::dequant_row((strata::quant::Type) from, src + r * src_row, f.data(), n_in)) { bad = 1; return; }
                if (to == 0) std::memcpy(dst + r * dst_row, f.data(), (size_t) n_in * 4);
                else if (to == 13) strata::quant::quantize_q5_K_ref(f.data(), dst + r * dst_row, n_in);
                else { bad = 2; return; }
            }
    };
    std::vector<std::thread> t;
    for (int i = 0; i < 10; ++i) t.emplace_back(work);
    for (auto& x : t) x.join();
    return bad;
}
