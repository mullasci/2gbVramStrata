// src/fourgbvram/expert_dot_bench.cpp - how fast the CPU experts' dot products read a model's own routed experts, a
// thread at a time and with several threads at once.  A benchmark, not a test.
//
//   fourgbvram_expert_dot_bench MODEL.gguf [--threads 1,10] [--seconds 3] [--layers A-B] [--kernels SUBSTR] [--check N]
//   fourgbvram_expert_dot_bench MODEL.gguf --list      (the routed experts' tensor types, layer by layer)
//
// The routed experts' matrices are grouped by kind (tensor type and row length: gate and up of 2,048 values, down of
// 512 for Qwen3.6-35B-A3B).  For each kind and each of its kernels (the contract's one-row kernels this CPU runs, and its
// four-row ones), every thread takes experts of the chosen layers at random and multiplies all the rows of one by one
// activation row, as a decode step does: four rows a call with a four-row kernel.  The threads start together and stop
// at the same time; each one's rate is its quantized weight bytes over its own time.  The lines give the mean rate a
// thread, the slowest and fastest thread, and their sum.  Where the layer has unpacked rows for the type (unpack_rows()), the
// experts are also unpacked once and their kernels timed ("unpacked:"): their rate counts the packed bytes of the same rows, so
// every line of a kind is the same work; the bytes they read are unpacked_row_bytes() / row_bytes() times that.  After its
// measurement each thread times its clock (clock_ghz()), which gives the cycles a block of 256 values took.
//
// --check N first takes N experts of each kind through every kernel and counts the values whose bits differ from the
// kernel the engine takes (dot_kernel()); exit 1 when one does.
#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace Q = strata::quant;

namespace {

struct Tensor {
    std::string name;
    uint32_t type = 0;
    std::vector<uint64_t> dims;
    uint64_t off = 0;
};

// Just enough of GGUF v3 for the tensor directory.
struct Gguf {
    const uint8_t* base = nullptr;
    size_t size = 0;
    size_t data = 0;
    std::vector<Tensor> tensors;

    explicit Gguf(const char* path) {
        const int fd = ::open(path, O_RDONLY);
        if (fd < 0) throw std::runtime_error(std::string("cannot open ") + path);
        struct stat st {};
        fstat(fd, &st);
        size = (size_t) st.st_size;
        void* m = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) throw std::runtime_error("mmap failed");
        base = (const uint8_t*) m;
        const uint8_t* p = base;
        auto u32 = [&] { uint32_t v; std::memcpy(&v, p, 4); p += 4; return v; };
        auto u64 = [&] { uint64_t v; std::memcpy(&v, p, 8); p += 8; return v; };
        auto str = [&] { const uint64_t n = u64(); std::string s((const char*) p, n); p += n; return s; };
        if (u32() != 0x46554747u) throw std::runtime_error("not a GGUF file");
        u32();   // version
        const uint64_t n_tensors = u64(), n_kv = u64();
        uint32_t alignment = 32;
        auto skip = [&](auto&& self, uint32_t t) -> void {
            static const int size_of[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
            if (t == 8) { str(); return; }
            if (t == 9) {
                const uint32_t et = u32();
                const uint64_t n = u64();
                for (uint64_t i = 0; i < n; ++i) self(self, et);
                return;
            }
            if (t > 12) throw std::runtime_error("unknown GGUF value type");
            p += size_of[t];
        };
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = str();
            const uint32_t t = u32();
            if (key == "general.alignment" && t == 4) { alignment = u32(); continue; }
            skip(skip, t);
        }
        for (uint64_t i = 0; i < n_tensors; ++i) {
            Tensor tn;
            tn.name = str();
            const uint32_t nd = u32();
            for (uint32_t d = 0; d < nd; ++d) tn.dims.push_back(u64());
            tn.type = u32();
            tn.off = u64();
            tensors.push_back(std::move(tn));
        }
        data = ((size_t) (p - base) + alignment - 1) / alignment * alignment;
    }
};

// One expert matrix: `rows` rows of n values at w, row_bytes apart.
struct Matrix {
    const uint8_t* w;
    int rows;
};

struct Kind {
    int type = 0;
    int n = 0;
    size_t row_bytes = 0;
    std::vector<Matrix> experts;    // every expert of every chosen layer's tensors of this kind
    size_t urow_bytes = 0;          // their unpacked rows, where the layer has them
    std::vector<Matrix> uexperts;
    std::vector<uint8_t> ubuf;
};

struct Kernel {
    std::string name;
    Q::DotFn one = nullptr;
    Q::DotX4Fn four = nullptr;
    bool unpacked = false;
};

// all rows of m times a: four at a time with a four-row kernel, the rest (and all rows of a one-row kernel) one at a time
inline void products(const Kernel& k, const Kind& kd, const Matrix& m, const void* a, float* out, Q::DotFn tail) {
    const size_t rb = k.unpacked ? kd.urow_bytes : kd.row_bytes;
    int r = 0;
    if (k.four)
        for (; r + 4 <= m.rows; r += 4) k.four(kd.n, out + r, m.w + (size_t) r * rb, rb, a);
    for (; r < m.rows; ++r) (k.one ? k.one : tail)(kd.n, out + r, m.w + (size_t) r * rb, a);
}

// A routed experts' tensor, blk.L.ffn_WHAT_exps.weight: its layer and what it is (gate, up, down, gate_up).
bool routed(const Tensor& t, int* layer, std::string* what) {
    const std::string& s = t.name;
    const std::string tail = "_exps.weight";
    const size_t f = s.find(".ffn_");
    if (s.rfind("blk.", 0) != 0 || f == std::string::npos || s.size() < tail.size() ||
        s.compare(s.size() - tail.size(), tail.size(), tail) != 0)
        return false;
    *layer = std::atoi(s.c_str() + 4);
    if (what) *what = s.substr(f + 5, s.size() - tail.size() - (f + 5));
    return true;
}

// This thread's clock in GHz: a chain of dependent adds, one a cycle, for about 20 ms.
double clock_ghz() {
    using C = std::chrono::steady_clock;
    const auto t0 = C::now();
    uint64_t x = 0;
    const long n = 20'000'000;
    for (long i = 0; i < n; ++i) {
#if defined(__GNUC__)
        __asm__ volatile("add $1, %0\n\tadd $1, %0\n\tadd $1, %0\n\tadd $1, %0" : "+r"(x));
#else
        x += 4;
#endif
    }
    const double s = std::chrono::duration<double>(C::now() - t0).count();
    return (double) x / s / 1e9;
}

std::vector<int> parse_list(const char* s) {
    std::vector<int> v;
    for (const char* p = s; *p;) {
        v.push_back(std::atoi(p));
        while (*p && *p != ',') ++p;
        if (*p == ',') ++p;
    }
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: fourgbvram_expert_dot_bench MODEL.gguf [--threads 1,10] [--seconds 3] [--layers A-B] "
                             "[--kernels SUBSTR] [--check N]\n");
        return 2;
    }
    std::vector<int> threads = {1, 10};
    double seconds = 3.0;
    int layer0 = 0, layer1 = 1 << 20, check = 0;
    bool list = false;
    std::string only;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--threads" && i + 1 < argc) threads = parse_list(argv[++i]);
        else if (a == "--seconds" && i + 1 < argc) seconds = std::atof(argv[++i]);
        else if (a == "--layers" && i + 1 < argc) std::sscanf(argv[++i], "%d-%d", &layer0, &layer1);
        else if (a == "--kernels" && i + 1 < argc) only = argv[++i];
        else if (a == "--check" && i + 1 < argc) check = std::atoi(argv[++i]);
        else if (a == "--list") list = true;
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    try {
        Gguf g(argv[1]);
        const Q::Arith arith = Q::default_arith();
        if (list) {
            std::map<int, std::string> by_layer;
            for (const Tensor& t : g.tensors) {
                int layer = -1;
                std::string what;
                if (!routed(t, &layer, &what)) continue;
                const Q::TypeInfo* ti = Q::type_info((int) t.type);
                by_layer[layer] += " " + what + "=" + (ti ? ti->name : "?");
            }
            for (const auto& [l, s] : by_layer) std::printf("layer %d:%s\n", l, s.c_str());
            return 0;
        }
        std::map<std::pair<int, int>, Kind> kinds;
        size_t touched = 0;
        for (const Tensor& t : g.tensors) {
            int layer = -1;
            if (!routed(t, &layer, nullptr)) continue;
            if (layer < layer0 || layer > layer1 || t.dims.size() != 3) continue;
            Kind& k = kinds[{(int) t.type, (int) t.dims[0]}];
            k.type = (int) t.type;
            k.n = (int) t.dims[0];
            k.row_bytes = Q::row_bytes(k.type, k.n);
            const size_t stride = k.row_bytes * t.dims[1];
            for (uint64_t e = 0; e < t.dims[2]; ++e)
                k.experts.push_back({g.base + g.data + t.off + e * stride, (int) t.dims[1]});
            touched += stride * t.dims[2];
        }
        // fault the pages in, so the first measurement does not pay for them
        volatile uint8_t sink = 0;
        for (auto& [key, k] : kinds)
            for (const Matrix& m : k.experts)
                for (size_t o = 0; o < (size_t) m.rows * k.row_bytes; o += 4096) sink = sink + m.w[o];
        std::printf("expert_dot_bench: contract %s, best isa %s, layers %d-%d, %.0f MiB of experts, %.1f s a measurement\n",
                    Q::arith_name(arith), Q::isa_name(Q::best_isa()), layer0, std::min(layer1, 999), touched / 1048576.0,
                    seconds);

        int failed = 0;
        for (auto& [key, kd] : kinds) {
            const Q::TypeInfo* ti = Q::type_info(kd.type);
            const Q::DotKernel* engine = Q::dot_kernel(ti->type, arith);
            const Q::ActKernel* act = Q::act_kernel(ti->act, arith);
            if (!engine || !act) continue;
            std::vector<Kernel> ks;
            const Q::DotKernel* ones[16];
            const int n1 = Q::dot_kernels(ti->type, arith, ones, 16);
            for (int i = 0; i < n1; ++i)
                if ((int) ones[i]->isa <= (int) Q::best_isa() && Q::isa_ok(ones[i]->isa))
                    ks.push_back({std::string("one:") + ones[i]->name + (ones[i] == engine ? " (engine)" : ""), ones[i]->fn,
                                  nullptr});
            const Q::DotX4Kernel* fours[16];
            const int n4 = Q::dot_x4_kernels(ti->type, arith, fours, 16);
            for (int i = 0; i < n4; ++i)
                if (Q::isa_ok(fours[i]->isa)) ks.push_back({std::string("x4:") + fours[i]->name, nullptr, fours[i]->fn});
            kd.urow_bytes = Q::unpacked_row_bytes(ti->type, kd.n);
            const Q::UnpackedKernels uk = Q::unpacked_kernels(ti->type, arith);
            if (kd.urow_bytes && uk.dot) {
                size_t total = 0;
                for (const Matrix& m : kd.experts) total += (size_t) m.rows * kd.urow_bytes;
                kd.ubuf.resize(total);
                size_t at = 0;
                for (const Matrix& m : kd.experts) kd.uexperts.push_back({kd.ubuf.data() + at, m.rows}), at += (size_t) m.rows * kd.urow_bytes;
                const auto t0 = std::chrono::steady_clock::now();
                const int nt = std::max(1u, std::thread::hardware_concurrency() / 2);
                std::vector<std::thread> th;
                std::atomic<bool> ok{true};
                for (int t = 0; t < nt; ++t)
                    th.emplace_back([&, t] {
                        for (size_t e = (size_t) t; e < kd.experts.size(); e += (size_t) nt)
                            if (!Q::unpack_rows(ti->type, kd.n, kd.experts[e].w, kd.ubuf.data() + (kd.uexperts[e].w - kd.ubuf.data()),
                                                kd.experts[e].rows))
                                ok = false;
                    });
                for (auto& t : th) t.join();
                if (!ok) throw std::runtime_error("unpack_rows failed");
                std::printf("unpacked %s: %.0f MiB (%.3fx) in %.2f s on %d threads\n", ti->name, total / 1048576.0,
                            (double) kd.urow_bytes / kd.row_bytes,
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), nt);
                ks.push_back({"unpacked:one", uk.dot, nullptr, true});
                if (uk.x4) ks.push_back({"unpacked:x4", nullptr, uk.x4, true});
            }
            if (!only.empty())
                ks.erase(std::remove_if(ks.begin(), ks.end(),
                                        [&](const Kernel& k) { return k.name.find(only) == std::string::npos &&
                                                                      k.name.find("(engine)") == std::string::npos; }),
                         ks.end());

            std::mt19937 rng(1234u + (uint32_t) kd.type);
            std::normal_distribution<float> nd(0.f, 1.f);
            std::vector<float> x((size_t) kd.n);
            for (float& v : x) v = nd(rng);
            std::vector<uint8_t> a(Q::row_bytes((int) ti->act, kd.n));
            act->fn(x.data(), a.data(), kd.n);
            const int max_rows = std::max_element(kd.experts.begin(), kd.experts.end(), [](const Matrix& p, const Matrix& q) {
                                     return p.rows < q.rows;
                                 })->rows;
            std::printf("\n%s, rows of %d values (%zu bytes), %zu expert matrices\n", ti->name, kd.n, kd.row_bytes,
                        kd.experts.size());

            if (check > 0) {
                std::vector<float> want((size_t) max_rows), got((size_t) max_rows);
                for (const Kernel& k : ks) {
                    long differ = 0, values = 0;
                    std::mt19937 pick(99u);
                    for (int c = 0; c < check; ++c) {
                        const size_t e = pick() % kd.experts.size();
                        const Matrix& m = kd.experts[e];
                        for (int r = 0; r < m.rows; ++r) engine->fn(kd.n, &want[(size_t) r], m.w + (size_t) r * kd.row_bytes, a.data());
                        products(k, kd, k.unpacked ? kd.uexperts[e] : m, a.data(), got.data(), engine->fn);
                        for (int r = 0; r < m.rows; ++r, ++values)
                            differ += std::memcmp(&want[(size_t) r], &got[(size_t) r], sizeof(float)) != 0;
                    }
                    std::printf("  check %-40s %ld of %ld values differ from the engine's kernel\n", k.name.c_str(), differ, values);
                    failed += differ != 0;
                }
            }

            for (const int nt : threads) {
                for (const Kernel& k : ks) {
                    std::atomic<int> ready{0};
                    std::atomic<bool> go{false};
                    std::vector<double> rate((size_t) nt), secs((size_t) nt), ghz((size_t) nt);
                    std::vector<std::thread> th;
                    for (int t = 0; t < nt; ++t) {
                        th.emplace_back([&, t] {
                            std::mt19937 pick(7u + 31u * (uint32_t) t);
                            std::vector<float> out((size_t) max_rows);
                            ready.fetch_add(1);
                            while (!go.load(std::memory_order_acquire)) {}
                            using C = std::chrono::steady_clock;
                            const auto t0 = C::now();
                            const auto stop = t0 + std::chrono::duration<double>(seconds);
                            size_t bytes = 0;
                            float acc = 0.f;
                            auto now = t0;
                            do {
                                const size_t e = pick() % kd.experts.size();
                                const Matrix& m = k.unpacked ? kd.uexperts[e] : kd.experts[e];
                                products(k, kd, m, a.data(), out.data(), engine->fn);
                                acc += out[0];
                                bytes += (size_t) m.rows * kd.row_bytes;
                                now = C::now();
                            } while (now < stop);
                            const double s = std::chrono::duration<double>(now - t0).count();
                            rate[(size_t) t] = bytes / s / 1e9;
                            secs[(size_t) t] = s + (acc == 12345.f ? 1e-9 : 0.0);
                            ghz[(size_t) t] = clock_ghz();
                        });
                    }
                    while (ready.load() < nt) {}
                    go.store(true, std::memory_order_release);
                    for (auto& t : th) t.join();
                    double sum = 0, lo = 1e30, hi = 0, cyc = 0, clk = 0;
                    const double block_bytes = (double) kd.row_bytes * 256.0 / kd.n;
                    for (int t = 0; t < nt; ++t) {
                        const double r = rate[(size_t) t];
                        sum += r, lo = std::min(lo, r), hi = std::max(hi, r), clk += ghz[(size_t) t];
                        cyc += ghz[(size_t) t] * block_bytes / r;
                    }
                    std::printf("  threads %2d  %-40s  GB/s a thread %6.3f (min %6.3f, max %6.3f)  all threads %7.2f  %5.2f GHz  "
                                "%5.1f cycles a block\n", nt, k.name.c_str(), sum / nt, lo, hi, sum, clk / nt, cyc / nt);
                    std::fflush(stdout);
                }
            }
        }
        (void) sink;
        return failed ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "expert_dot_bench: %s\n", e.what());
        return 2;
    }
}
