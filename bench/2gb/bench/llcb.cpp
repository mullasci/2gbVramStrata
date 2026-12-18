// llcb.cpp - llama.cpp's tensors of one forward pass, for the engine's --dump-layers lines: each named tensor whose
// name starts with one of the given prefixes, its first token's row: n, sum, sum of |x| and the first three values.
//   llcb MODEL IDS_FILE PREFIX...   (CPU only; the ids are one batch)
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
static std::vector<std::string> g_prefix;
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
static bool wanted(const char* name) {
    for (const std::string& p : g_prefix)
        if (std::strncmp(name, p.c_str(), p.size()) == 0) return true;
    return false;
}
static bool cb(struct ggml_tensor* t, bool ask, void*) {
    if (ask) return wanted(t->name);
    if (t->type == GGML_TYPE_I32) {   // the indexer's picks: the last token's row of cell indices, DIR/<name>.i32
        const int64_t row = t->ne[0], rows = ggml_nelements(t) / row;
        std::vector<int32_t> v((size_t) ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(int32_t));
        if (const char* dir = std::getenv("LLCB_DIR"))
            if (FILE* f = std::fopen((std::string(dir) + "/" + t->name + ".i32").c_str(), "wb")) {
                std::fwrite(v.data() + (rows - 1) * row, sizeof(int32_t), (size_t) row, f);
                std::fclose(f);
            }
        std::printf("%-24s ne=[%lld,%lld,%lld,%lld] i32\n", t->name, (long long) t->ne[0], (long long) t->ne[1],
                    (long long) t->ne[2], (long long) t->ne[3]);
        return true;
    }
    if (t->type != GGML_TYPE_F32) return true;
    // the last token's row: [n, T] -> n values, [n, hc, T] -> n * hc (a residual's: ne[1] == 4, ne[0] == 2048, also when
    // the last layer has kept one token and ggml counts two dims)
    const int nd = ggml_n_dims(t);
    const bool streams = nd >= 3 || (t->ne[0] == 2048 && t->ne[1] == 4 && std::strncmp(t->name, "l_last", 6) == 0);
    const int64_t row = streams ? t->ne[0] * t->ne[1] : t->ne[0];
    const int64_t tokens = streams ? t->ne[2] : nd >= 2 ? t->ne[1] : 1;
    std::vector<float> v((size_t) ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
    const int64_t at = (tokens - 1) * row;
    if (at < 0 || at + row > (int64_t) v.size()) return true;
    const float* x = v.data() + at;
    double sum = 0, abs = 0;
    for (int64_t i = 0; i < row; ++i) { sum += x[i]; abs += std::fabs(x[i]); }
    if (const char* dir = std::getenv("LLCB_DIR")) {   // the row whole: DIR/<name>.f32, a repeated name as <name>#2
        static std::vector<std::string> seen;
        std::string base = std::string(dir) + "/" + t->name, path = base + ".f32";
        for (int k = 2; std::find(seen.begin(), seen.end(), path) != seen.end(); ++k) path = base + "#" + std::to_string(k) + ".f32";
        seen.push_back(path);
        if (FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(x, sizeof(float), (size_t) row, f);
            std::fclose(f);
        }
    }
    std::printf("%-24s ne=[%lld,%lld,%lld] n=%lld sum=%.6f abs=%.6f first=%.6f %.6f %.6f\n", t->name,
                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) row, sum, abs,
                x[0], row > 1 ? x[1] : 0.f, row > 2 ? x[2] : 0.f);
    return true;
}
int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: see the source\n"); return 2; }
    for (int i = 3; i < argc; ++i) g_prefix.push_back(argv[i]);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model* m = llama_model_load_from_file(argv[1], mp);
    if (!m) { std::fprintf(stderr, "load failed\n"); return 1; }
    const std::vector<llama_token> ids = read_ids(argv[2]);
    const int n = (int) ids.size();
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) n + 16;
    cp.n_batch = cp.n_ubatch = (uint32_t) std::max(n, 1);
    cp.n_threads = cp.n_threads_batch = 10;
    cp.cb_eval = cb;
    cp.cb_eval_user_data = nullptr;
    llama_context* ctx = llama_init_from_model(m, cp);
    if (!ctx) { std::fprintf(stderr, "context failed\n"); return 1; }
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
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(m);
    return 0;
}
