// qbits.cu OUT - what Mmq::quantize() writes for every type with block sums and two without, on made-up rows (normal, a few channels 30
// times larger, a row and some blocks of zeros), straight and by ids, 2,048 and 1,152 values a row.  Run once as built and once with
// STRATA_FOURGBVRAM_MMQ_SUMS=float; qbits.py compares the two files.
#include "mmq.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <random>
#include <vector>
int main(int argc, char** argv) {
    FILE* f = argc > 1 ? std::fopen(argv[1], "wb") : nullptr; if (!f) return 2;
    std::mt19937 g(7); std::normal_distribution<float> N;
    constexpr int kRows = 100;
    for (int cols : {2048, 1152}) {
        std::vector<float> x((size_t) kRows * cols); std::vector<int32_t> ids(kRows);
        for (int r = 0; r < kRows; ++r) { ids[r] = (r * 37 + 11) % kRows;
            for (int c = 0; c < cols; ++c) x[(size_t) r * cols + c] = r == 5 || (r % 7 == 0 && c / 64 == 3) ? 0.f : N(g) * (c % 97 ? 1.f : 30.f) * (1 + r % 9); }
        float* dx; int32_t* di; void* q; const size_t bytes = strata::fourgbvram::Mmq::q8_bytes(kRows, cols);
        if (cudaMalloc(&dx, x.size() * 4) || cudaMalloc(&di, ids.size() * 4) || cudaMalloc(&q, bytes)) return 1;
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(di, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
        for (int type : {2, 3, 7, 10, 12, 13, 14, 16, 19, 8, 11}) {   // 2 3 7 12 13 19: a sum per 32 (ggml_type); 10 (Q2_K): per 16; the rest: none
            for (int by = 0; by < 2; ++by) {
                cudaMemset(q, 0, bytes); strata::fourgbvram::Mmq::quantize(dx, by ? di : nullptr, q, type, cols, cols, kRows, nullptr); cudaDeviceSynchronize();
                std::vector<char> h(bytes); if (cudaMemcpy(h.data(), q, bytes, cudaMemcpyDeviceToHost)) return 1;
                const int32_t head[4] = {type, cols, by, (int32_t) bytes}; std::fwrite(head, 4, 4, f); std::fwrite(h.data(), 1, bytes, f);
            }
        }
        cudaFree(dx); cudaFree(di); cudaFree(q);
    }
    return std::fclose(f);
}
