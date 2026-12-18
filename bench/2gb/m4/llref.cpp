// llref.cpp - llama.cpp's reference for the engine's logits (M4's quality check).
//   llref MODEL --tokenize TEXT_FILE            the text's token ids, comma separated, to stdout (no BOS: Qwen has none)
//   llref MODEL --logits IDS_FILE OUT.f32 [NGL] every position's logits, n_vocab floats a row, one batch of the ids
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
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
    mp.n_gpu_layers = argc > 5 ? std::atoi(argv[5]) : 0;
    mp.vocab_only = tok;
    llama_model* m = llama_model_load_from_file(argv[1], mp);
    if (!m) { std::fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab* vocab = llama_model_get_vocab(m);
    if (tok) {
        std::ifstream f(argv[3]);
        std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        std::vector<llama_token> t(s.size() + 16);
        const int n = llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), t.data(), (int32_t) t.size(), false, false);
        if (n < 0) { std::fprintf(stderr, "tokenize failed\n"); return 1; }
        for (int i = 0; i < n; ++i) std::printf(i ? ",%d" : "%d", t[i]);
        std::printf("\n");
        return 0;
    }
    const std::vector<llama_token> ids = read_ids(argv[3]);
    const int n = (int) ids.size();
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) n + 16;
    cp.n_batch = (uint32_t) n;
    cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 10;
    llama_context* ctx = llama_init_from_model(m, cp);
    if (!ctx) { std::fprintf(stderr, "context failed\n"); return 1; }
    llama_batch b = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; ++i) {
        b.token[i] = ids[i];
        b.pos[i] = i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = 1;
    }
    b.n_tokens = n;
    if (llama_decode(ctx, b) != 0) { std::fprintf(stderr, "decode failed\n"); return 1; }
    const int nv = llama_vocab_n_tokens(vocab);
    FILE* out = std::fopen(argv[4], "wb");
    for (int i = 0; i < n; ++i) std::fwrite(llama_get_logits_ith(ctx, i), sizeof(float), (size_t) nv, out);
    std::fclose(out);
    std::fprintf(stderr, "%d rows of %d logits\n", n, nv);
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(m);
    return 0;
}
