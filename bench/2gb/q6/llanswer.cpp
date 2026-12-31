// llanswer.cpp MODEL N OUT.tsv PROMPT.ids[:ANSWER.ids]... ... - what llama.cpp writes after a prompt, and what it makes of answers written elsewhere, on the
// CPU.  The prompts share a beginning, which it reads once, in batches of 512.  After each prompt it writes N tokens, each the likeliest, up to the end of the
// turn, and then reads each ANSWER of that prompt, a token at a time; all of them are branches, forgotten afterwards.  Its own answers go to stdout, a line a
// prompt: the prompt's name, a tab, the ids.  OUT.tsv has a line a token: the prompt, "own" or the ANSWER's name, the token's number, the token, its
// probability, the likeliest token there, that one's probability.
//   g++ -O2 -std=c++17 -I $L/include -I $L/ggml/include llanswer.cpp -o llanswer -L $B -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,$B
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using Ids = std::vector<llama_token>;

static Ids ids_of(const std::string& path) {
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "no %s\n", path.c_str()); std::exit(1); }
    const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    Ids v;
    for (const char* p = s.c_str(); *p;) {
        char* e;
        const long x = std::strtol(p, &e, 10);
        if (e == p) { ++p; continue; }
        v.push_back((llama_token) x);
        p = e;
    }
    if (v.empty()) { std::fprintf(stderr, "%s has no ids\n", path.c_str()); std::exit(1); }
    return v;
}

static std::string name_of(const std::string& path) {
    const std::string f = path.substr(path.find_last_of('/') + 1);
    return f.substr(0, f.rfind(".ids"));
}

int main(int argc, char** argv) {
    if (argc < 5) return std::fprintf(stderr, "llanswer MODEL N OUT.tsv PROMPT.ids[:ANSWER.ids]... ...\n"), 2;
    struct Prompt { std::string name; Ids ids; std::vector<std::pair<std::string, Ids>> answers; };
    std::vector<Prompt> prompts;
    for (int i = 4; i < argc; ++i) {
        Prompt p;
        std::string rest = argv[i];
        for (bool first = true; !rest.empty(); first = false) {
            const size_t c = rest.find(':');
            const std::string path = rest.substr(0, c);
            rest = c == std::string::npos ? "" : rest.substr(c + 1);
            if (first) p.name = name_of(path), p.ids = ids_of(path);
            else p.answers.emplace_back(name_of(path), ids_of(path));
        }
        prompts.push_back(std::move(p));
    }
    const int n_own = std::atoi(argv[2]);
    size_t same = prompts[0].ids.size() - 1, longest = 0;   // the beginning all prompts share, short of the shortest one's last token
    for (const Prompt& p : prompts) {
        size_t k = 0;
        while (k < same && k + 1 < p.ids.size() && p.ids[k] == prompts[0].ids[k]) ++k;
        same = k;
        longest = std::max(longest, p.ids.size());
    }
    constexpr int kBatch = 512;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model* m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 1;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) (longest + 4096);
    cp.n_batch = cp.n_ubatch = kBatch;
    cp.n_threads = cp.n_threads_batch = 10;
    cp.n_seq_max = 2;   // the shared beginning and a branch, whose cells are the same up to where they part
    cp.kv_unified = true;
    llama_context* ctx = llama_init_from_model(m, cp);
    if (!ctx) return 1;
    llama_memory_t mem = llama_get_memory(ctx);
    const llama_vocab* vocab = llama_model_get_vocab(m);
    const int nv = llama_vocab_n_tokens(vocab);
    llama_batch b = llama_batch_init(kBatch, 0, 1);
    FILE* out = std::fopen(argv[3], "w");
    if (!out) return 1;

    // feeds n tokens as sequence seq from position pos on; the logits after the last one if asked for
    const auto feed = [&](const llama_token* t, int n, int seq, int pos, bool last) -> const float* {
        const float* l = nullptr;
        for (int i = 0; i < n; i += kBatch) {
            const int k = std::min(kBatch, n - i);
            for (int j = 0; j < k; ++j) {
                b.token[j] = t[i + j];
                b.pos[j] = pos + i + j;
                b.n_seq_id[j] = 1;
                b.seq_id[j][0] = seq;
                b.logits[j] = last && i + j == n - 1;
            }
            b.n_tokens = k;
            if (llama_decode(ctx, b) != 0) { std::fprintf(stderr, "decode failed at %d\n", pos + i); std::exit(1); }
            if (last && i + k == n) l = llama_get_logits_ith(ctx, k - 1);
        }
        return l;
    };
    const auto best = [&](const float* l) { return (int) (std::max_element(l, l + nv) - l); };
    const auto prob = [&](const float* l, int i, float top) {
        double s = 0;
        for (int j = 0; j < nv; ++j) s += std::exp((double) l[j] - top);
        return std::exp((double) l[i] - top) / s;
    };
    const auto line = [&](const Prompt& p, const std::string& who, int i, int tok, const float* l) {
        const int a = best(l);
        std::fprintf(out, "%s\t%s\t%d\t%d\t%.6f\t%d\t%.6f\n", p.name.c_str(), who.c_str(), i, tok, prob(l, tok, l[a]), a, prob(l, a, l[a]));
    };

    feed(prompts[0].ids.data(), (int) same, 0, 0, false);
    std::fprintf(stderr, "%zu tokens read for %zu prompts\n", same, prompts.size());
    for (const Prompt& p : prompts) {
        const int n = (int) p.ids.size();
        const auto branch = [&] {
            llama_memory_seq_rm(mem, 1, -1, -1);
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            return feed(p.ids.data() + same, n - (int) same, 1, (int) same, true);
        };
        const float* l = branch();
        std::printf("%s\t", p.name.c_str());
        for (int i = 0; i < n_own; ++i) {
            const llama_token a = best(l);
            line(p, "own", i, a, l);
            std::printf("%s%d", i ? "," : "", a);
            if (llama_vocab_is_eog(vocab, a)) break;
            l = feed(&a, 1, 1, n + i, true);
        }
        std::printf("\n");
        for (const auto& [name, ans] : p.answers) {
            l = branch();
            for (int i = 0; i < (int) ans.size(); ++i) {
                line(p, name, i, ans[(size_t) i], l);
                if (i + 1 < (int) ans.size()) l = feed(&ans[(size_t) i], 1, 1, n + i, true);
            }
        }
    }
    return std::fclose(out) != 0;
}
