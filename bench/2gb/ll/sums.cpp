// sums.cpp MODEL TENSOR [ROWS] - the error of a Q4_K / Q5_K matrix's products with inputs rounded to 8 bits, a scale per 32 values, when each
// block's minimum multiplies (a) the sum of the inputs as rounded, as the engine's kernels for single tokens do, (b) the sum of the
// inputs before the rounding, as llama.cpp's CUDA kernels for prompt batches do, (c) as b, scale and sum in 16-bit floats, as those hold them.
// Against products in doubles.  Inputs: normal, and normal with one value in 64 ten times as large.  Compiled as llayers.cpp.
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
int main(int argc, char** argv) {
    if (argc < 3) return 2;
    ggml_context* c = nullptr; gguf_init_params ip{true, &c}; gguf_context* g = gguf_init_from_file(argv[1], ip); if (!g) return 1;
    ggml_tensor* t = ggml_get_tensor(c, argv[2]); const int64_t id = gguf_find_tensor(g, argv[2]); if (!t || id < 0) return 1;
    const int n = (int) t->ne[0], rows = std::min<int>(argc > 3 ? atoi(argv[3]) : 256, (int) t->ne[1]); const size_t rb = ggml_row_size(t->type, n);
    std::vector<char> w(rb * rows); FILE* f = fopen(argv[1], "rb"); fseeko(f, (off_t) (gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id)), SEEK_SET); if (fread(w.data(), 1, w.size(), f) != w.size()) return 1; fclose(f);
    const bool q5 = t->type == GGML_TYPE_Q5_K; if (!q5 && t->type != GGML_TYPE_Q4_K) { printf("%s is %s\n", argv[2], ggml_type_name(t->type)); return 1; }
    const size_t bs = ggml_type_size(t->type); std::vector<float> v(n); std::mt19937 r(1); std::normal_distribution<double> N;
    for (int heavy = 0; heavy < 2; ++heavy) {
        double s2 = 0, e[3] = {0, 0, 0};
        for (int k = 0; k < 16; ++k) {
            std::vector<double> x(n), xh(n), s(n / 32), sq(n / 32), sc(n / 32);
            for (int i = 0; i < n; ++i) x[i] = N(r) * (heavy && r() % 64 == 0 ? 10 : 1);
            for (int b = 0; b < n / 32; ++b) { double m = 0; for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(x[b * 32 + i])); const double d = m / 127; sc[b] = d;
                for (int i = 0; i < 32; ++i) { const double y = x[b * 32 + i]; xh[b * 32 + i] = std::round(y / d); s[b] += y; sq[b] += d * xh[b * 32 + i]; } }
            const auto half = [](double y) { return (double) ggml_fp16_to_fp32(ggml_fp32_to_fp16((float) y)); };
            for (int o = 0; o < rows; ++o) {
                ggml_get_type_traits(t->type)->to_float(w.data() + rb * o, v.data(), n); double ex = 0, a = 0, bb = 0, cc = 0;
                for (int b = 0; b < n / 32; ++b) {   // a block of 32: its minimum is what the file's 6-bit fields say
                    const uint8_t* B = (const uint8_t*) w.data() + rb * o + bs * (b / 8); ggml_fp16_t dh, mh; std::memcpy(&dh, B, 2); std::memcpy(&mh, B + 2, 2); const uint8_t* q = B + 4; const int j = b % 8;
                    const int mn = j < 4 ? q[4 + j] & 63 : (q[8 + j - 4] & 15) | ((q[4 + j - 4] >> 6) << 4); const double m = (double) ggml_fp16_to_fp32(mh) * mn;
                    double p = 0; for (int i = 0; i < 32; ++i) { const double z = v[b * 32 + i]; ex += z * x[b * 32 + i]; p += (z + m) * xh[b * 32 + i]; }
                    a += p * sc[b] - m * sq[b]; bb += p * sc[b] - m * s[b]; cc += p * half(sc[b]) - m * half(s[b]);
                }
                s2 += ex * ex; e[0] += (a - ex) * (a - ex); e[1] += (bb - ex) * (bb - ex); e[2] += (cc - ex) * (cc - ex);
            }
        }
        printf("%s %s, %s inputs: error of the products, relative: sums as rounded %.3f%%, sums before rounding %.3f%% (%.1f times), the same in halves %.3f%%\n", argv[2], ggml_type_name(t->type), heavy ? "uneven" : "normal",
               100 * sqrt(e[0] / s2), 100 * sqrt(e[1] / s2), sqrt(e[1] / e[0]), 100 * sqrt(e[2] / s2));
    }
}
