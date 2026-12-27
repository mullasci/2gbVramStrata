"""stages.patch.py TREE - puts a recorder into a copy of the engine's source (never into the repository's own): with
STRATA_STAGES=FILE and no recorded launches (--no-graphs), Qwen3.6's layers write what their attention part (stage 0) and
their experts (stage 1) add to the residual: a header of four int32 (layer, stage, first position, rows), then rows x width
floats.  The computation is not touched."""
import sys
p = sys.argv[1] + "/src/fourgbvram/qwen35.cpp"; s = open(p, encoding="utf-8").read()
def swap(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
swap("// A layer from its input to its router's copy.", """// measuring only (bench/2gb/ll/stages.patch.py)
static void stage_out(int il, int stage, int64_t pos, const float* dev, int n, int width, void* stream, bool recording) {
    static FILE* f = [] { const char* p = std::getenv("STRATA_STAGES"); return p && *p ? std::fopen(p, "wb") : nullptr; }();
    if (!f) return;
    if (recording) throw std::logic_error("STRATA_STAGES needs --no-graphs");
    static std::vector<float> h;
    h.resize((size_t) n * width);
    if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess ||
        cudaMemcpy(h.data(), dev, h.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) throw std::runtime_error("STRATA_STAGES: copy");
    const int32_t head[4] = {il, stage, (int32_t) pos, n};
    if (std::fwrite(head, 4, 4, f) != 4 || std::fwrite(h.data(), 4, h.size(), f) != h.size()) throw std::runtime_error("STRATA_STAGES: write");
    std::fflush(f);
}

// A layer from its input to its router's copy.""")
swap("""        attn(B, il, pos_, n);
    }
    dbg("attn", il, ao_, n_embd_);
""", """        attn(B, il, pos_, n);
    }
    dbg("attn", il, ao_, n_embd_);
    stage_out(il, 0, pos_, ao_, n, n_embd_, st_, recording_);
""")
swap("""    axpy(fo_, 1.f, r_, n * n_embd_, true, st_);
}

void Qwen35::output_rows""", """    stage_out(il, 1, pos_, fo_, n, n_embd_, st_, recording_);
    axpy(fo_, 1.f, r_, n * n_embd_, true, st_);
}

void Qwen35::output_rows""")
open(p, "w", encoding="utf-8").write(s)
