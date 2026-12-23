// llrefub.cpp MODEL IDS OUT.f32 FROM [UBATCH] - llama.cpp's logits, n_vocab floats a row, after each token of IDS from
// position FROM on, on the CPU, read in batches of 512 in micro-batches of UBATCH (512).  Two micro-batch sizes give
// llama.cpp's own rounding on a text: the yardstick for the engine's distance from it (kl.sh).
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
int main(int argc, char** argv) {
    if (argc < 5) return 2;
    std::ifstream f(argv[2]);
    const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<llama_token> ids;
    for (const char* p = s.c_str(); *p;) {
        char* e;
        const long x = std::strtol(p, &e, 10);
        if (e == p) { ++p; continue; }
        ids.push_back((llama_token) x);
        p = e;
    }
    const int n = (int) ids.size(), from = std::atoi(argv[4]);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model* m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 1;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) n + 16;
    cp.n_batch = 512;
    cp.n_ubatch = argc > 5 ? (uint32_t) std::atoi(argv[5]) : 512;
    cp.n_threads = cp.n_threads_batch = 10;
    llama_context* ctx = llama_init_from_model(m, cp);
    if (!ctx) return 1;
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    FILE* out = std::fopen(argv[3], "wb");
    if (!out) return 1;
    llama_batch b = llama_batch_init(512, 0, 1);
    long rows = 0;
    for (int i = 0; i < n; i += 512) {
        const int k = n - i < 512 ? n - i : 512;
        for (int j = 0; j < k; ++j) {
            b.token[j] = ids[i + j];
            b.pos[j] = i + j;
            b.n_seq_id[j] = 1;
            b.seq_id[j][0] = 0;
            b.logits[j] = i + j >= from;
        }
        b.n_tokens = k;
        if (llama_decode(ctx, b) != 0) { std::fprintf(stderr, "decode failed at %d\n", i); return 1; }
        for (int j = 0; j < k; ++j)
            if (i + j >= from) { std::fwrite(llama_get_logits_ith(ctx, j), sizeof(float), (size_t) nv, out); ++rows; }
    }
    if (std::fclose(out) != 0) return 1;
    std::fprintf(stderr, "%ld rows of %d logits\n", rows, nv);
    return 0;
}
