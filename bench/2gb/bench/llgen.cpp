// llgen.cpp - llama.cpp's greedy reference (M5: Qwen4's 128/128 tokens).
//   llgen MODEL --tokenize TEXT_FILE                 the text's ids (special tokens parsed), comma separated
//   llgen MODEL --gen IDS_FILE N [LOGITS.f32] [NGL]  N greedy tokens after the ids (argmax, no sampler), comma
//                                                    separated; LOGITS gets the logits each token was taken from
//                                                    (N rows of n_vocab floats)
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
static std::vector<llama_token> read_ids(const char* path) {
    std::ifstream f(path);
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<llama_token> v;
    for (const char* p = s.c_str(); *p;) {
        char* e;
        const long x = std::strtol(p, &e, 10);
        if (e == p) { ++p; continue; }
        v.push_back((llama_token) x);
        p = e;
    }
    return v;
}
int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: see the source\n"); return 2; }
    llama_backend_init();
    const bool tok = std::strcmp(argv[2], "--tokenize") == 0;
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = argc > 6 ? std::atoi(argv[6]) : 0;
    mp.vocab_only = tok;
    llama_model* m = llama_model_load_from_file(argv[1], mp);
    if (!m) { std::fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab* vocab = llama_model_get_vocab(m);
    if (tok) {
        std::ifstream f(argv[3]);
        std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        std::vector<llama_token> t(s.size() + 16);
        const int n = llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), t.data(), (int32_t) t.size(), false, true);
        if (n < 0) { std::fprintf(stderr, "tokenize failed\n"); return 1; }
        for (int i = 0; i < n; ++i) std::printf(i ? ",%d" : "%d", t[i]);
        std::printf("\n");
        return 0;
    }
    const std::vector<llama_token> ids = read_ids(argv[3]);
    const int n = (int) ids.size();
    const int gen = std::atoi(argv[4]);
    FILE* lo = argc > 5 && std::strcmp(argv[5], "-") != 0 ? std::fopen(argv[5], "wb") : nullptr;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) (n + gen + 16);
    cp.n_batch = (uint32_t) n;
    cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 10;
    llama_context* ctx = llama_init_from_model(m, cp);
    if (!ctx) { std::fprintf(stderr, "context failed\n"); return 1; }
    const int nv = llama_vocab_n_tokens(vocab);
    llama_batch b = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; ++i) {
        b.token[i] = ids[i];
        b.pos[i] = i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = i == n - 1;
    }
    b.n_tokens = n;
    if (llama_decode(ctx, b) != 0) { std::fprintf(stderr, "decode failed\n"); return 1; }
    int pos = n;
    for (int g = 0; g < gen; ++g) {
        const float* l = llama_get_logits_ith(ctx, -1);
        if (lo) std::fwrite(l, sizeof(float), (size_t) nv, lo);
        int best = 0;
        for (int v = 1; v < nv; ++v)
            if (l[v] > l[best]) best = v;
        std::printf(g ? ",%d" : "%d", best);
        std::fflush(stdout);
        if (g + 1 == gen) break;
        b.n_tokens = 1;
        b.token[0] = best;
        b.pos[0] = pos++;
        b.n_seq_id[0] = 1;
        b.seq_id[0][0] = 0;
        b.logits[0] = 1;
        if (llama_decode(ctx, b) != 0) { std::fprintf(stderr, "decode failed at %d\n", g); return 1; }
    }
    std::printf("\n");
    if (lo) std::fclose(lo);
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(m);
    return 0;
}
