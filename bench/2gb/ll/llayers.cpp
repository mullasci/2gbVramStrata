// llayers.cpp - llama.cpp's Qwen3.6 (qwen35moe) on the CPU, layer by layer, beside a recording of another run (stages.patch.py):
//   llayers MODEL IDS --logits OUT.f32 --from N [--exact] [--states FILE [--upto K] [--until P]] [--record FILE] [--also FILE --stats PREFIX]
// --exact    every product of a quantized matrix in 32-bit floats, on the weights as they are: no input rounded to 8 bits;
//            attention caches in 32 bits.  The yardstick for both programs' rounding.
// --states   the residual stream after each part of each layer up to K (all) is set to the recorded run's, so that every part
//            works on the inputs that run had: what a part adds then differs by that part's own error alone.  --until P: at the
//            positions before P only; from there on the run goes its own way, from the state and the caches those left.
// --record   what each part adds, in the recording's format.
// --stats    with --states: this run's parts (x) against the recorded ones (e) and, --also, another program's on the same inputs (l):
//            PREFIX.tsv, a line a layer and part: sums over all positions; PREFIX.f32, |x|2 |e-x|2 |l-x|2 a position ([part][layer][pos][3]).
// --errors E X --kinds gax [--scale F]   the run goes its own way from its own inputs, but what each part of the kinds named adds (g GDN,
//            a attention, x experts) gets another program's error on top: E, what that program's parts added (a recording), less X, the exact
//            parts on the same inputs (--exact --states E --record X), times F (1).  --signs SEED: and times +1 or -1, drawn for each part of
//            each layer (std::mt19937, the layers' parts before the experts first); 0, all +1.  The signs are printed.
// Reads in batches of 512, as e2.sh's reference.   g++ -O3 -march=native -std=c++17 -pthread, with llama.cpp's headers, -lllama -lggml -lggml-base -lggml-cpu
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"
#include <immintrin.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace {
[[noreturn]] void die(const std::string& s) { std::fprintf(stderr, "llayers: %s\n", s.c_str()); std::exit(1); }

// ---- exact products: a quantized row to floats (kept a while: a block of 16 rows meets 16 columns), and a dot in floats
template <int T> void dot_exact(int n, float* out, size_t, const void* row, size_t, const void* col, size_t, int) {
    constexpr int kKept = 64;
    struct Kept { const void* key = nullptr; int n = 0; std::vector<float> v; };
    static thread_local std::vector<Kept> kept(kKept);
    static thread_local int next = 0;
    Kept* k = nullptr;
    for (Kept& c : kept) if (c.key == row && c.n == n) { k = &c; break; }
    if (!k) {
        k = &kept[(size_t) next]; next = (next + 1) % kKept;
        k->key = row; k->n = n; k->v.resize((size_t) n);
        ggml_get_type_traits((ggml_type) T)->to_float(row, k->v.data(), n);
    }
    const float *a = k->v.data(), *b = (const float*) col;
    __m256 s[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    int i = 0;
    for (; i + 32 <= n; i += 32)
        for (int j = 0; j < 4; ++j) s[j] = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8 * j), _mm256_loadu_ps(b + i + 8 * j), s[j]);
    float t[8]; _mm256_storeu_ps(t, _mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3])));
    double d = 0; for (float x : t) d += x;
    for (; i < n; ++i) d += (double) a[i] * b[i];
    *out = (float) d;
}
template <int T> void exact_one() {
    auto* t = const_cast<ggml_type_traits_cpu*>(ggml_get_type_traits_cpu((ggml_type) T));
    const size_t page = (size_t) sysconf(_SC_PAGESIZE); const uintptr_t a = (uintptr_t) t & ~(page - 1), e = (uintptr_t) (t + 1);
    if (mprotect((void*) a, e - a, PROT_READ | PROT_WRITE) != 0) die("mprotect");
    t->vec_dot = dot_exact<T>; t->vec_dot_type = GGML_TYPE_F32; t->nrows = 1;
}
void exact() {
    exact_one<GGML_TYPE_Q8_0>(); exact_one<GGML_TYPE_Q6_K>(); exact_one<GGML_TYPE_Q5_K>(); exact_one<GGML_TYPE_Q4_K>(); exact_one<GGML_TYPE_Q3_K>();
    exact_one<GGML_TYPE_Q2_K>(); exact_one<GGML_TYPE_IQ4_XS>(); exact_one<GGML_TYPE_IQ3_S>(); exact_one<GGML_TYPE_IQ3_XXS>(); exact_one<GGML_TYPE_IQ2_XS>();
}

// ---- a recording: where each layer's part has each position's row
struct States {
    std::vector<const float*> at; int nl = 0, n = 0;
    const float* row(int part, int il, int pos) const { return at[((size_t) part * nl + il) * n + pos]; }
    void open(const char* path, int layers, int tokens, int width) {
        nl = layers; n = tokens; at.assign((size_t) 2 * nl * n, nullptr);
        const int fd = ::open(path, O_RDONLY); struct stat st;
        if (fd < 0 || fstat(fd, &st) != 0) die(std::string("cannot open ") + path);
        const char* p = (const char*) mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_PRIVATE, fd, 0); ::close(fd);
        if (p == MAP_FAILED) die("mmap");
        long twice = 0;
        for (size_t o = 0; o + 16 <= (size_t) st.st_size;) {
            int32_t h[4]; std::memcpy(h, p + o, 16); o += 16;
            if (h[0] < 0 || h[0] >= nl || h[1] < 0 || h[1] > 1 || h[2] < 0 || h[3] < 1 || h[2] + h[3] > n) die("a header of " + std::to_string(h[0]) + " " + std::to_string(h[1]) + " " + std::to_string(h[2]) + " " + std::to_string(h[3]));
            if (o + (size_t) h[3] * width * 4 > (size_t) st.st_size) die("the recording ends early");
            for (int i = 0; i < h[3]; ++i, o += (size_t) width * 4) {
                const float*& a = at[((size_t) h[1] * nl + h[0]) * n + h[2] + i]; twice += a != nullptr; a = (const float*) (p + o);
            }
        }
        long none = 0; for (const float* a : at) none += a == nullptr;
        if (none || twice) die(std::to_string(none) + " rows missing, " + std::to_string(twice) + " twice in " + path);
    }
};

struct Sums { double x2 = 0, e2 = 0, l2 = 0, ex2 = 0, lx2 = 0, el2 = 0, exx = 0, lxx = 0, exlx = 0; std::vector<double> me, ml, mx; };
struct Run {
    int width = 0, nl = 0, n = 0, pos = 0, m = 0, upto = -1, until = 1 << 30;
    States e, l; bool force = false, also = false; std::string kinds; std::vector<float> scale;   // scale: [part][layer]
    std::vector<float> r;                 // the recorded run's residual stream at the batch's rows
    std::vector<Sums> sums; std::vector<float> per; FILE* rec = nullptr; long seen = 0;
};

// the layer's number if the tensor is `name`-<number>, or -1
int layer_of(const ggml_tensor* t, const char* name) {
    const size_t k = std::strlen(name);
    if (std::strncmp(t->name, name, k) != 0 || t->name[k] != '-') return -1;
    char* end; const long il = std::strtol(t->name + k + 1, &end, 10); return *end ? -1 : (int) il;
}
// which part's output a tensor is.  A GDN layer's inner sum is called attn_output too; its own is linear_attn_out
int part_of(const ggml_tensor* t, int* il) {
    if ((*il = layer_of(t, "linear_attn_out")) >= 0) return 0;
    if ((*il = layer_of(t, "attn_output")) >= 0) return (*il + 1) % 4 == 0 ? 0 : -1;
    if ((*il = layer_of(t, "ffn_out")) >= 0) return 1;
    return -1;
}

bool on_tensor(ggml_tensor* t, bool ask, void* user) {
    Run& R = *(Run*) user; int il; const int part = part_of(t, &il);
    const bool in = std::strncmp(t->name, "model.input_embed", 17) == 0;
    const int a = layer_of(t, "attn_residual"), o = layer_of(t, "l_out");
    if (ask) return part >= 0 || (R.force && (in || a >= 0 || o >= 0));
    if (part < 0 && !in && a < 0 && o < 0) return true;
    if (t->type != GGML_TYPE_F32 || ggml_nelements(t) != (int64_t) R.m * R.width || !ggml_is_contiguous(t)) die(std::string("the shape of ") + t->name);
    float* v = (float*) t->data; const size_t w = (size_t) R.width;
    if (part >= 0) {
        ++R.seen;
        if (R.rec) { const int32_t h[4] = {il, part, R.pos, R.m}; if (std::fwrite(h, 4, 4, R.rec) != 4 || std::fwrite(v, 4, w * R.m, R.rec) != w * R.m) die("write"); }
        if (!R.sums.empty()) {
            Sums& S = R.sums[(size_t) (part * R.nl + il)]; if (S.me.empty()) { S.me.assign(w, 0); S.ml.assign(w, 0); S.mx.assign(w, 0); }
            for (int i = 0; i < R.m; ++i) {
                const float *x = v + i * w, *e = R.e.row(part, il, R.pos + i), *l = R.also ? R.l.row(part, il, R.pos + i) : x;
                double x2 = 0, e2 = 0, l2 = 0, ex2 = 0, lx2 = 0, el2 = 0, exx = 0, lxx = 0, exlx = 0;
                for (size_t k = 0; k < w; ++k) {
                    const double X = x[k], E = (double) e[k] - X, L = (double) l[k] - X;
                    x2 += X * X; e2 += (double) e[k] * e[k]; l2 += (double) l[k] * l[k]; ex2 += E * E; lx2 += L * L; el2 += (E - L) * (E - L); exx += E * X; lxx += L * X; exlx += E * L;
                    S.me[k] += E; S.ml[k] += L; S.mx[k] += X;
                }
                S.x2 += x2; S.e2 += e2; S.l2 += l2; S.ex2 += ex2; S.lx2 += lx2; S.el2 += el2; S.exx += exx; S.lxx += lxx; S.exlx += exlx;
                float* q = &R.per[((size_t) (part * R.nl + il) * R.n + R.pos + i) * 3]; q[0] = (float) x2; q[1] = (float) ex2; q[2] = (float) lx2;
            }
        }
        if (!R.kinds.empty() && R.kinds.find(part ? 'x' : (il + 1) % 4 == 0 ? 'a' : 'g') != std::string::npos)
            for (int i = 0; i < R.m; ++i) {
                const float *e = R.e.row(part, il, R.pos + i), *x = R.l.row(part, il, R.pos + i), c = R.scale[(size_t) (part * R.nl + il)]; float* q = v + i * w;
                for (size_t k = 0; k < w; ++k) q[k] += c * (e[k] - x[k]);
            }
        return true;
    }
    if (!R.force) return true;
    if (in) { R.r.assign(v, v + w * R.m); return true; }
    const int p = a >= 0 ? 0 : 1, at = a >= 0 ? a : o;   // the sums as the engine makes them: the part's row onto the residual
    if (at > R.upto) return true;
    const int rows = std::min(R.m, R.until - R.pos); if (rows <= 0) return true;
    for (int i = 0; i < rows; ++i) { const float* d = R.e.row(p, at, R.pos + i); float* q = &R.r[i * w]; for (size_t k = 0; k < w; ++k) q[k] += d[k]; }
    std::memcpy(v, R.r.data(), w * rows * 4);
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    std::string logits, states, also, stats, record, errors, right, kinds; float scale = 1; unsigned signs = 0; int from = 0, upto = -1, until = 1 << 30; bool ex = false;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i]; const auto val = [&] { if (++i >= argc) die(a + " needs a value"); return std::string(argv[i]); };
        if (a == "--exact") ex = true; else if (a == "--logits") logits = val(); else if (a == "--from") from = std::stoi(val()); else if (a == "--states") states = val();
        else if (a == "--upto") upto = std::stoi(val()); else if (a == "--until") until = std::stoi(val()); else if (a == "--record") record = val(); else if (a == "--also") also = val(); else if (a == "--stats") stats = val();
        else if (a == "--errors") { errors = val(); right = val(); } else if (a == "--kinds") kinds = val(); else if (a == "--scale") scale = std::stof(val()); else if (a == "--signs") signs = (unsigned) std::stoul(val()); else die("unknown " + a);
    }
    std::ifstream f(argv[2]); const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()); std::vector<llama_token> ids;
    for (const char* p = s.c_str(); *p;) { char* e; const long x = std::strtol(p, &e, 10); if (e == p) { ++p; continue; } ids.push_back((llama_token) x); p = e; }
    const int n = (int) ids.size();
    llama_backend_init();
    if (ex) exact();
    llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0; if (ex) mp.use_extra_bufts = false;
    llama_model* m = llama_model_load_from_file(argv[1], mp); if (!m) die("cannot load the model");
    Run R; R.width = llama_model_n_embd(m); R.nl = 40; R.n = n; R.upto = upto < 0 ? R.nl - 1 : upto; R.until = until;
    if (!states.empty()) { R.force = true; R.e.open(states.c_str(), R.nl, n, R.width); }
    if (!also.empty()) { R.also = true; R.l.open(also.c_str(), R.nl, n, R.width); }
    if (errors.empty() != kinds.empty() || (!errors.empty() && R.force)) die("--errors needs --kinds, and no --states");
    if (!errors.empty()) { R.e.open(errors.c_str(), R.nl, n, R.width); R.l.open(right.c_str(), R.nl, n, R.width); R.kinds = kinds; R.scale.assign((size_t) 2 * R.nl, scale); }
    if (signs) {
        if (errors.empty()) die("--signs needs --errors");
        std::mt19937 g(signs); std::string t; for (float& c : R.scale) { const bool minus = g() & 1; if (minus) c = -c; t += minus ? '-' : '+'; }
        std::fprintf(stderr, "signs of seed %u: %s\n", signs, t.c_str());
    }
    if (!stats.empty()) { if (!R.force) die("--stats needs --states"); R.sums.resize((size_t) 2 * R.nl); R.per.assign((size_t) 2 * R.nl * n * 3, 0.f); }
    if (!record.empty() && !(R.rec = std::fopen(record.c_str(), "wb"))) die("cannot write " + record);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) n + 16; cp.n_batch = cp.n_ubatch = 512; cp.n_threads = cp.n_threads_batch = 10; cp.cb_eval = on_tensor; cp.cb_eval_user_data = &R;
    if (ex) { cp.type_k = cp.type_v = GGML_TYPE_F32; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; }
    llama_context* ctx = llama_init_from_model(m, cp); if (!ctx) die("no context");
    const size_t nv = (size_t) llama_vocab_n_tokens(llama_model_get_vocab(m));
    FILE* out = logits.empty() ? nullptr : std::fopen(logits.c_str(), "wb"); if (!logits.empty() && !out) die("cannot write " + logits);
    llama_batch b = llama_batch_init(512, 0, 1); long rows = 0;
    for (int i = 0; i < n; i += 512) {
        const int k = std::min(512, n - i);
        for (int j = 0; j < k; ++j) { b.token[j] = ids[(size_t) (i + j)]; b.pos[j] = i + j; b.n_seq_id[j] = 1; b.seq_id[j][0] = 0; b.logits[j] = i + j >= from; }
        b.n_tokens = k; R.pos = i; R.m = k; R.seen = 0;
        if (llama_decode(ctx, b) != 0) die("decode failed at " + std::to_string(i));
        if (R.seen != 2 * R.nl) die(std::to_string(R.seen) + " parts seen in a batch, not " + std::to_string(2 * R.nl));
        for (int j = 0; j < k && out; ++j) if (i + j >= from) { if (std::fwrite(llama_get_logits_ith(ctx, j), 4, nv, out) != nv) die("write"); ++rows; }
    }
    if ((out && std::fclose(out) != 0) || (R.rec && std::fclose(R.rec) != 0)) die("close");
    if (!stats.empty()) {
        FILE* o = std::fopen((stats + ".tsv").c_str(), "w"); if (!o) die("cannot write " + stats);
        std::fprintf(o, "part\tlayer\tx2\te2\tl2\tex2\tlx2\tel2\texx\tlxx\texlx\tmean_ex2\tmean_lx2\tmean_x2\tn\n");
        const auto sq = [n](const std::vector<double>& v) { double s = 0; for (double x : v) s += (x / n) * (x / n); return s; };
        for (int p = 0; p < 2; ++p) for (int il = 0; il < R.nl; ++il) { const Sums& S = R.sums[(size_t) (p * R.nl + il)];
            std::fprintf(o, "%d\t%d\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%d\n", p, il, S.x2, S.e2, S.l2, S.ex2, S.lx2, S.el2, S.exx, S.lxx, S.exlx, sq(S.me), sq(S.ml), sq(S.mx), n); }
        std::fclose(o); o = std::fopen((stats + ".f32").c_str(), "wb"); if (!o || std::fwrite(R.per.data(), 4, R.per.size(), o) != R.per.size() || std::fclose(o)) die("write " + stats);
    }
    std::fprintf(stderr, "%ld rows of %zu logits\n", rows, nv);
    llama_free(ctx); llama_model_free(m); return 0;
}
