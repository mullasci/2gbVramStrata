// llprobe.cpp MODEL PLAN CTX [UBATCH] > OUT.tsv - how likely llama.cpp makes given answers at several lengths of one conversation, on the CPU, its
// attention caches in 16 bits (its default).  PLAN, which copylen.py plan writes, a line each:
//   R id,id,...           the conversation goes on with these tokens
//   B name from id,id,... a branch, forgotten afterwards: a question and its right answer, whose first token is number `from` of these.  A line for each token
//                         of the answer: name, its number in the answer, the token, its probability, the likeliest token there and that one's probability
//   g++ -O2 -std=c++17 -I $L/include -I $L/ggml/include llprobe.cpp -o llprobe -L $B -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,$B
#include "llama.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<llama_token> ids_of(const std::string& s) {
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
    if (argc < 4) return std::fprintf(stderr, "llprobe MODEL PLAN CTX [UBATCH]\n"), 2;
    std::ifstream plan(argv[2]);
    if (!plan) return std::fprintf(stderr, "no %s\n", argv[2]), 1;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model* m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 1;
    constexpr int kBatch = 512;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) std::atoi(argv[3]);
    cp.n_batch = kBatch;
    cp.n_ubatch = argc > 4 ? (uint32_t) std::atoi(argv[4]) : kBatch;
    cp.n_threads = cp.n_threads_batch = 10;
    cp.n_seq_max = 2;        // the conversation and a branch, whose cells are the same up to where they part
    cp.kv_unified = true;
    llama_context* ctx = llama_init_from_model(m, cp);
    if (!ctx) return 1;
    llama_memory_t mem = llama_get_memory(ctx);
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    llama_batch b = llama_batch_init(kBatch, 0, 1);
    int at = 0;   // the conversation's length

    // reads ids as sequence seq from position pos on; what the model gives the token after each one from number `from - 1` on goes to seen()
    const auto read = [&](const std::vector<llama_token>& ids, int seq, int pos, int from, auto&& seen) {
        const int n = (int) ids.size();
        for (int i = 0; i < n; i += kBatch) {
            const int k = n - i < kBatch ? n - i : kBatch;
            for (int j = 0; j < k; ++j) {
                b.token[j] = ids[(size_t) (i + j)];
                b.pos[j] = pos + i + j;
                b.n_seq_id[j] = 1;
                b.seq_id[j][0] = seq;
                b.logits[j] = from >= 0 && i + j >= from - 1 && i + j + 1 < n;
            }
            b.n_tokens = k;
            if (llama_decode(ctx, b) != 0) { std::fprintf(stderr, "decode failed at %d\n", pos + i); std::exit(1); }
            for (int j = 0; j < k; ++j)
                if (b.logits[j]) seen(i + j + 1, llama_get_logits_ith(ctx, j));
        }
    };

    std::string line;
    while (std::getline(plan, line)) {
        std::istringstream in(line);
        std::string kind, name, list;
        in >> kind;
        const auto t0 = std::chrono::steady_clock::now();
        const auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
        if (kind == "R") {
            in >> list;
            const std::vector<llama_token> ids = ids_of(list);
            read(ids, 0, at, -1, [](int, const float*) {});
            at += (int) ids.size();
            std::fprintf(stderr, "%zu tokens read in %.0f s (%.1f tok/s), %d in all\n", ids.size(), secs(), (double) ids.size() / secs(), at);
        } else if (kind == "B") {
            int from = 0;
            in >> name >> from >> list;
            const std::vector<llama_token> ids = ids_of(list);
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            double least = 1;
            read(ids, 1, at, from, [&](int i, const float* x) {
                int best = 0;
                for (int t = 1; t < nv; ++t)
                    if (x[t] > x[best]) best = t;
                double sum = 0;
                for (int t = 0; t < nv; ++t) sum += std::exp((double) (x[t] - x[best]));
                const llama_token right = ids[(size_t) i];
                const double p = std::exp((double) (x[right] - x[best])) / sum;
                least = std::min(least, p);
                std::printf("%d\t%s\t%d\t%d\t%.8f\t%d\t%.8f\n", at, name.c_str(), i - from, right, p, best, 1 / sum);
            });
            std::fflush(stdout);
            if (!llama_memory_seq_rm(mem, 1, -1, -1)) return std::fprintf(stderr, "the branch cannot be forgotten\n"), 1;
            std::fprintf(stderr, "  %s: %zu tokens in %.0f s, the least likely %.2f%%\n", name.c_str(), ids.size(), secs(), 100 * least);
        } else if (!kind.empty()) return std::fprintf(stderr, "what is %s?\n", kind.c_str()), 1;
    }
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(m);
    return 0;
}
