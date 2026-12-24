// src/fourgbvram/qwen35.hpp - Qwen3.5 and Qwen3.6 with routed experts (llama.cpp architecture "qwen35moe"), and the models
// trained from them.
//
// One residual stream.  Three layers in four have a recurrent attention, the gated delta net; the fourth has
// attention over the keys and values of every token so far, with a rotary embedding and a gate on its output.
// Every layer's FFN is routed experts with a gated shared one.  One more block after the model's, with the plain
// attention, guesses a token ahead.
//
// Qwen4 (llama.cpp architecture "qwen4exp") is the same layers with four residual streams joined by low-rank
// hyper-connections in place of the norms, a sigmoid where Qwen3.6's delta net gates its output with a SiLU, and one
// layer that adds an embedding of the last three tokens, gathered from an n-gram table that stays in host RAM.
#pragma once

#include <algorithm>
#include <cstdlib>

#include "cold_feed.hpp"
#include "engine.hpp"
#include "gdn_mma_control.hpp"

namespace strata::fourgbvram {

class Qwen35 final : public Engine {
public:
    ~Qwen35() override;
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;
    bool sees() const override { return !clover_; }

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    void check_draft_block() override;
    size_t recurrent_floats() const override;
    bool snaps_spread() const override { return true; }
    // English answers write no token past 77,000, Chinese prose one in twenty past 131,072, and guesses from the
    // first 131,072 still write a Chinese answer faster than from all 248,320; with --head-rows (Qwen4 on a small
    // card) from the rows the card has
    int guess_vocab() const override { return head_card_ > 0 ? std::min(131072, head_card_) : 131072; }
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    size_t extra_bytes() const override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    void alloc_caches() override;
    void assign_scratch() override;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    bool scratch_layouts() const override { return true; }
#endif
    int widest() const override;
    int streams() const override { return hc_; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void shift_rows(ptrdiff_t by) override;
    bool output_norm() const override { return !qwen4_; }
    void prefetch_layer(int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void moe_shared(const Layer& L, int il, int n) override;
    void block_attend(int64_t pos, int n) override;
    void block_rows(int64_t pos, int n) override;
    // Qwen4's draft block (blk.40) reads the model's hc streams and writes its own (qwen4_draft_in())
    int draft_width() const override { return qwen4_ ? hc_ * n_embd_ : n_embd_; }
    void draft_out(int first, int rows, float* h) override;
    void draft_block_rows(const int32_t* tokens, int64_t pos, const float* h, int n) override;
    void draft_step(int32_t token, int i) override;
    void load_drafter() override;
    int head_key(int il, int n) const override;
    bool batch_heads() const override { return true; }
    bool rows_snaps() const override { return true; }
    int64_t turn(int64_t row) const override;
    int block_mask() const override { return mask_; }
    void route_block(int il, float* scores, int n) override;

private:
    /// A layer's weights beside the ones every architecture has (Layer), and its places in the state and caches.
    struct Block {
        bool gdn = false;   ///< the gated delta net; else attention over the cache
        Dev wo;
        // gated delta net
        Dev wqkv, wz, conv, dt, a, alpha, beta, o_norm;
        // Clover's, for a block of tokens that see each other (gdn_block()): the convolution's taps over the next
        // three tokens, and a head's logit scale and the bias and log factor of its weight on the state
        Dev conv_right, bd_scale, bd_hist_b, bd_hist_c;
        float* past = nullptr;   ///< the convolution's: 3 * conv_dim
        float* s = nullptr;      ///< v_heads * s_dim * s_dim
        // attention
        Dev wq, wk, wv, q_norm, k_norm;
        uint16_t* keys = nullptr;   ///< max_context * n_kv * head_dim, fp16
        uint16_t* vals = nullptr;
        // q8_0 cache (opt-in): codes are n_kv*head_dim int8 a row; scales are one fp16 per 32-value block
        // (n_kv*(head_dim/32) a row).  Used instead of keys/vals when Options::kv_format == kQ8_0.  With kv_rs_ the
        // four point into a sequence's one array of codes and one of scales, kv_rs_ codes a row.
        int8_t*   k_codes  = nullptr;
        uint16_t* k_scales = nullptr;
        int8_t*   v_codes  = nullptr;
        uint16_t* v_scales = nullptr;
        // q4_0 cache (opt-in, --kv q4_0): the Q4_0 rows themselves, 18 bytes per 32 values; the attention reads the
        // q8 codes above, dequantized from them.  Without --kv-resident they are the whole cache.
        block_q4_0* k_q4 = nullptr;
        block_q4_0* v_q4 = nullptr;
        // --kv k8v5 (CUDA opt-in): WHT256-rotated Q8_0 K (k_codes/k_scales above) + Q5_1 V (v_q5).
        void* v_q5 = nullptr;
        // --kv-resident N (N < max_context): the caches above hold only the last N rows (row p at p % N), and the
        // host copy of the whole context is pinned RAM here, in the cache's own format.  Attention streams the cold
        // rows from it through the staging buffers (attn_stream()).
        uint16_t*   h_keys     = nullptr;
        uint16_t*   h_vals     = nullptr;
        int8_t*     h_k_codes  = nullptr;
        uint16_t*   h_k_scales = nullptr;
        int8_t*     h_v_codes  = nullptr;
        uint16_t*   h_v_scales = nullptr;
        block_q4_0* h_k_q4     = nullptr;
        block_q4_0* h_v_q4     = nullptr;
        int next_attn = -1;   ///< for a layer: the next attention layer (kv-resident's prefetch target), or -1
        Dev sh_gate_inp;   ///< the shared expert's gate
        // Qwen4: the hyper-connections before the token mixer and before the FFN, each its streams' norm weights
        // (hc * n_embd), its down projection with the inject rows after it (hc_lr + hc outputs) and its up one
        Dev hc_attn_norm, hc_attn_di, hc_attn_up, hc_ffn_norm, hc_ffn_di, hc_ffn_up;
        // Qwen4's n-gram layer: its key and value projections, the three grouped norms' weights, the convolution's
        // taps, and in state_ the convolution's history ((kern - 1) * n-gram rows of hc * n_embd, oldest first)
        Dev ple_key, ple_value, ple_nk, ple_nq, ple_nc, ple_conv;
        float* ple_hist = nullptr;
        // Qwen4's indexer (an attention layer's): its query and key projections and their norms, and every
        // position's raw key, fp16 (as llama.cpp's indexer cache), which travels with the layer's cache rows
        Dev idx_q, idx_k, idx_qn, idx_kn;
        uint16_t* idx_raw = nullptr;
        // --kv-resident (M5): idx_raw is the host copy (pinned RAM, written and read by the card over the bus), and
        // the whole blocks' keys, normed and turned, are kept here a block at a time (idx_nb of them are current)
        // instead of pooled again from every raw key at every call
        float* idx_kb = nullptr;
        int64_t idx_nb = 0;
        bool idx_kb_host = false;   // idx_kb is in pinned RAM (qsa_kb_host())
    };

    /// Rows per staging buffer for the cold rows of a streamed cache (kv_stage_rows() takes at most this many).
    static constexpr int kKvStageRows = 8192;
    struct KvStage {
        uint16_t*   keys     = nullptr;
        uint16_t*   vals     = nullptr;
        int8_t*     k_codes  = nullptr;
        uint16_t*   k_scales = nullptr;
        int8_t*     v_codes  = nullptr;
        uint16_t*   v_scales = nullptr;
        block_q4_0* k_q4     = nullptr;
        block_q4_0* v_q4     = nullptr;
    };

    /// The ring's rows: --kv-resident N, or 0 when every row is resident (N >= max_context, or no N).
    int kv_ring() const { return opt_.kv_resident > 0 && opt_.kv_resident < opt_.max_context ? opt_.kv_resident : 0; }
    /// --kv-resident: the rows before this one that a token at position p attends to come from the host copy, the others
    /// from the ring; 0: all of them from the ring.  It is a function of p alone, so a token's sums over the two parts are
    /// the same by itself and in a window, whichever way the window goes through the layers (Engine::pick_way() times the
    /// two): taken from the call's last position, it was one row further for a window's first token than for that token
    /// alone, and Qwen3.6's greedy answers past 100,000 positions followed the clock (docs/BENCH-2GB.md, Appendix X).
    /// kSplitSpare: the later rows of a window are in the ring already, over the oldest ones.  Steps of kSplitStep: a
    /// window's tokens nearly always have one split, and so one read of the host copy.
    static constexpr int64_t kSplitSpare = 16, kSplitStep = 64;
    int64_t kv_split(int64_t p) const {
        const int64_t over = p + 1 + kSplitSpare - kv_ring(), step = kv_ring() >= 16 * kSplitStep ? kSplitStep : 1;
        return over <= 0 ? 0 : (over + step - 1) / step * step;
    }
    /// The rows of a call of n tokens from position pos that come from the host copy: a prompt batch's are those the ring
    /// has no place for.
    int64_t kv_cold(int64_t pos, int n) const;
    size_t score_n_ = 0;   ///< the floats of score_
    int kv_stage_rows() const {
        const int r = kv_ring();
        return r > 0 ? (r < kKvStageRows ? r : kKvStageRows) : 0;
    }
    /// The attention reads Q8_0 codes: a q8_0 cache, or a q4_0 one whose rows are dequantized to them.
    bool codes_read() const { return opt_.kv_format == KvFmt::kQ8_0 || opt_.kv_format == KvFmt::kQ4_0; }

    void gdn(Block& B, int n);
    void gdn_block_pass(Block& B, int n);
    void attn(Block& B, int il, int64_t pos, int n);
    void attn_block_pass(Block& B, int il, int64_t pos, int n);
    void attn_rows(Block& B, int il, int n);
    void attn_store(Block& B, int64_t pos, int n);
    /// Qwen4: the raw indexer keys of n tokens from position pos (their attention input in xn_), kept with their rows.
    void index_store(Block& B, int il, int64_t pos, int n);
    void store_ring(Block& B, int64_t pos, int n, const float* k, const float* v);
    void attn_run(Block& B, int il, int64_t pos, int n, bool whole);
    void attn_stream(Block& B, int il, int64_t pos, int n, bool whole, const float* q, float* out);
    void attn_piece(const float* q, const uint16_t* kc, const uint16_t* vc, Kvq8 kq8, Kvq8 vq8, int64_t pos, int n,
                    bool whole, float* out, float* ml_out, bool fd);
    void start_kv_stage_dma(const Block& B, int buf, int64_t row0, int m, bool wait_store = false);
    void copy_cold_q8(const Block& B, const KvStage& S, int64_t row0, int m);
    void sync_hot_ring(int64_t pos);
    void turn_of(int64_t row, int32_t* thw) const;
    const int32_t* turns(int64_t pos, int n, int64_t* first);

    // Qwen4
    /// The streams' read before a token mixer, an FFN or the output (llama.cpp's build_hc_mix): each stream normed
    /// with its weights (hx_), the low-rank gate (di_out gets down | inject, `stride` a token; hlo_, hg_), and the
    /// streams gated and averaged into out.
    void hc_in(const Dev& norm, const Dev& di, const Dev& up, float* di_out, int stride, const float* r, float* out,
               int n);
    void ple(Block& B, int n);
    size_t ple_hist_floats() const;
    /// Qwen4's sparse attention for n tokens from position pos, past qsa_budget() positions (llama.cpp's
    /// build_qsa_top_k and build_attn_qsa): each query's cells by the indexer, their cache rows gathered, attend() on
    /// those alone.  q_ holds the queries; att_ gets the attention.
    void qsa_attend(Block& B, int64_t pos, int n, int64_t first, const int32_t* axes);
    /// --kv-resident: a layer's block keys (idx_kb) of `bytes` in pinned RAM rather than on the card.  On the card up to
    /// kQsaCardKb a layer (contexts of about 8,000 positions: with the draft block (M6) the 2 GB card has no room
    /// for 11 layers of 6 MiB, and in RAM they read as fast); STRATA_QSA_KB=card or host decides instead.
    static constexpr size_t kQsaCardKb = size_t(2) << 20;
    static bool qsa_kb_host(size_t bytes) {
        const char* v = std::getenv("STRATA_QSA_KB");
        if (v && std::string(v) == "host") return true;
        if (v && std::string(v) == "card") return false;
        return bytes > kQsaCardKb;
    }
    /// STRATA_QSA=0: the attention over every cell, as if there were no indexer (a check of what it changes).
    static bool qsa_dense() {
        static const bool dense = [] {
            const char* v = std::getenv("STRATA_QSA");
            return v && std::atoi(v) == 0;
        }();
        return dense;
    }
    /// The positions a query attends to at most: the indexer's whole blocks and its own incomplete one.
    int qsa_budget() const { return idx_top_k_ + idx_ratio_ - 1; }
    /// The cells query position p attends to (qsa_select()'s count).
    int qsa_cells(int64_t p) const {
        const int64_t whole = (p + 1) / idx_ratio_;
        return (int) (std::min<int64_t>(whole, idx_top_k_ / idx_ratio_) * idx_ratio_ + (p + 1 - whole * idx_ratio_));
    }
    size_t idx_row_bytes() const { return idx_heads_ > 0 ? (size_t) n_attn_ * idx_dim_ * sizeof(uint16_t) : 0; }

    std::vector<Block> blocks_;   ///< one a layer of layers_
    bool qwen4_ = false;          ///< architecture qwen4exp
    int hc_ = 1, hc_lr_ = 0;      ///< Qwen4: residual streams, and the hyper-connections' rank
    Dev hc_head_norm_, hc_head_down_, hc_head_up_;   ///< Qwen4: the output's read of the streams
    Dev mtp_hc_norm_, mtp_hc_down_, mtp_hc_up_;      ///< Qwen4: the draft block's read of its streams (nextn.hc_head_*)
    float* dcat_ = nullptr;   ///< Qwen4's draft input: [enorm(embedding) | hnorm(stream)] for each token and stream
    float* dstr_ = nullptr;   ///< Qwen4's draft block's streams, kDraftChunk tokens
    static constexpr int kDraftChunk = 7;   ///< a call's tokens the draft block's input takes at a time: 28 rows, under
                                            ///< kStageRows, so not the prompt's products, whose buffers decode lends
    float* qwen4_draft_in(const int32_t* tokens, int64_t row, const float* h, int n);
    int ple_layer_ = -1;          ///< Qwen4: the layer with the n-gram embeddings, or -1
    int ple_ngram_ = 0, ple_per_ = 0, ple_kern_ = 0, ple_dim_ = 0, ple_heads_ = 0;
    int32_t ple_eos_ = 0;
    std::vector<uint64_t> ple_mult_;
    std::vector<uint32_t> ple_off_, ple_size_;
    const uint8_t* ple_table_ = nullptr;   ///< the n-gram table in the mapped file, a row ple_row_ bytes
    size_t ple_row_ = 0;
    uint32_t ple_type_ = 0;
    /// The tokens the n-gram layer took, by position modulo kPleRing: a call's predecessors are the last ones.
    /// More than a call's tokens, so that a checkpoint inside a long read still finds the ones before it.
    static constexpr int kPleRing = 4096;
    /// The tokens before a state's position that the n-gram layer needs to go on from it, kept with the state
    /// (extra_bytes()): an n-gram is at most 8 tokens (ple()'s ctx).
    static constexpr int kPleKeep = 7;
    int32_t ple_tok_[kPleRing] = {};
    int64_t ple_tok_at_[kPleRing] = {};
    // Qwen4 scratch: the streams normed, the gates, the low-rank activations, the attention's and the FFN's
    // down|inject rows (hdf_ from layer_head() to layer_tail()), the n-gram layer's embeddings (and their pinned
    // copy), values and gates
    float *hx_ = nullptr, *hg_ = nullptr, *hlo_ = nullptr, *hda_ = nullptr, *hdf_ = nullptr;
    float *emb_ = nullptr, *pval_ = nullptr, *pg_ = nullptr, *h_emb_ = nullptr;
    void* ple_ev_ = nullptr;   ///< the last copy out of h_emb_ is through
    // Qwen4's indexer: heads, key length, the whole blocks a query keeps (top_k / ratio) and the positions a block
    int idx_heads_ = 0, idx_dim_ = 0, idx_top_k_ = 0, idx_ratio_ = 0;
    static constexpr int kQsaGroup = 4;   ///< the queries whose rows are gathered at a time
    static constexpr int kQsaScore = 16;  ///< and those scored at a time, for one read of the block keys (qsa_score())
    float *iq_ = nullptr, *iqn_ = nullptr, *ikr_ = nullptr;   ///< a call's indexer queries (raw, normed and turned), keys
    float *ipool_ = nullptr, *ikb_ = nullptr;   ///< every whole block's pooled key, then normed and turned
    /// --kv-resident: the blocks pooled at a time into ipool_ (and normed into each layer's idx_kb)
    static constexpr int kQsaPoolBlocks = 4096;
    /// Layer il's block keys from block b on are no longer current: raw keys of theirs were or will be written.
    void keys_from(int il, int64_t b) {
        Block& B = blocks_[(size_t) il];
        if (!B.idx_kb) return;
        B.idx_nb = std::min(B.idx_nb, b);
        for (KeyStage& S : key_stage_)
            if (S.il == il) S.blocks = std::min(S.blocks, b);
    }
    /// The blocks whose raw keys start at position p or later are no longer current: rows from p were written.
    void qsa_forget(int64_t p) {
        for (int il = 0; il < (int) blocks_.size(); ++il) keys_from(il, p / idx_ratio_);
    }
    // The block keys ahead (--kv-resident).  A layer's are 15 MB at 120,000 positions, in pinned RAM, and a query's scores
    // read every one, with the card waiting for the bus.  The bus is idle while the CPU computes the experts, and so is the
    // staging buffer (idle_stage()): the next attention layer's keys are copied there meanwhile, two layers' in turn.
    struct KeyStage {
        float* at = nullptr;
        int il = -1;             ///< the layer whose keys these are; -1: none
        int64_t blocks = 0;      ///< its first blocks, as idx_kb has them now (keys_from())
        void* ready = nullptr;   ///< the copy in is through
    };
    KeyStage key_stage_[2];
    void* key_go_ = nullptr;     ///< what st_ had before a copy is through: the scores that read the keys the copy takes
                                 ///< the place of, and the attention's own reads over the bus
    void prefetch_keys(int il, int64_t pos);
    void stage_taken() override;
    void first_half(bool first) override { reread_ = first; }
    /// Fewer blocks than this are read from pinned RAM as fast as they are copied (256 KiB), and the newest are always.
    static constexpr int64_t kKeysAhead = 512;
    /// The sparse attention runs for n tokens from position pos.
    bool qsa_on(int64_t pos, int n) const { return qwen4_ && idx_heads_ > 0 && pos + n > qsa_budget() && !qsa_dense(); }
    int32_t* blk_axes_ = nullptr;               ///< a block's position on the three axes: its first
    int32_t* icells_ = nullptr;                 ///< kQsaScore queries' cells, qsa_budget() a query
    int* icount_ = nullptr;
    uint8_t* igather_ = nullptr;   ///< their gathered rows: K (codes, scales) then V, or K then V in fp16
    bool clover_ = false;         ///< a Clover file (architecture clover_moe): text only, its ssm_a is A_log itself
    int mask_ = -1;               ///< Clover's mask token, which its block of guesses is filled with; -1: no block
    float coreset_ = 0.f;         ///< Clover: a block's tokens choose among the experts of this share of its weight
                                  ///< (moe_block_coreset_top_p); 0: among all
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0, n_rot_ = 0;
    float theta_scale_ = 0;   ///< a rotary pair turns by position * theta_scale^pair
    int sections_ = 1;        ///< the pairs the rotary embedding's three axes take in turn before they start over
    int32_t* axes_ = nullptr;         ///< a call's positions on the three axes, when it has a picture's rows
    std::vector<int32_t> h_axes_;
    int64_t axes_pos_ = -1;           ///< the call axes_ holds: its first row, its rows and the pictures it was
    int axes_n_ = 0;                  ///< made for (images_set_)
    uint64_t axes_set_ = 0;
    int s_dim_ = 0, k_heads_ = 0, v_heads_ = 0, d_inner_ = 0, conv_dim_ = 0;
    int n_gdn_ = 0, n_attn_ = 0;
    size_t kv_rs_ = 0;   ///< q8_0 on CUDA: the codes of every attention layer's key and value a row (Kvq8::rs)
    GdnMmaControl gdn_mma_;           ///< captured request and per-engine capability (STRATA_GDN_MMA=1)
    int chunk_ = 1;   ///< tokens the attention takes at a time

    // device scratch
    float *proj_ = nullptr, *qkv_ = nullptr, *z_ = nullptr, *alpha_ = nullptr, *beta_ = nullptr, *gated_ = nullptr;
    float *qg_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr,
          *score_ = nullptr, *sg_ = nullptr;
    float* awork_ = nullptr;   ///< a prompt batch's attention (attend_batch)
    float* q8w_ = nullptr;             ///< a q8 prompt batch's K and V blocks, dequantized to fp16 (kwork | vwork)
    size_t work_halves_ = 0;           ///< the halves of each of q8w_'s two halves (kQ8WorkRows rows at most)
    int8_t* q8c_ = nullptr;            ///< --kv k8v5: queries quantized as int8 codes
    uint16_t* q8d_ = nullptr;          ///< --kv k8v5: query block deltas
    bool fattn_ = false;               ///< a prompt batch through fattn_q8() / fattn_f16() (STRATA_FATTN=0: never)
    bool fdec_ = false;                ///< a few tokens through fdec_q8() / fdec_f16() (STRATA_FDEC=0: never)
    bool fdec_block_ = false;          ///< opt-in STRATA_FDEC_BLOCK=1: attn_block_pass() also uses fdec_ when fdec_ is on
    int64_t fdec_from_ = 0;            ///< ...once the cache holds this many positions (STRATA_FDEC=1: from the first)
    bool hip_value_split_logged_ = false;   ///< STRATA_HIP_VALUE_SPLIT has reported its availability
    // --kv-resident: two staging buffers (ping-pong) for the cold rows read from host RAM, with a stream of their own
    // for the copies in, and events: each buffer's copy is done, and the compute is through reading it
    KvStage kv_stage_[2];
    void* kv_stream_ = nullptr;                 ///< a non-blocking stream for the host-to-VRAM copies
    void* kv_ev_[2] = {nullptr, nullptr};       ///< copy into kv_stage_[0/1] done
    void* kv_use_ev_[2] = {nullptr, nullptr};   ///< compute through reading kv_stage_[0/1]
    void* kv_store_ev_ = nullptr;               ///< the rows just written to the host copy (attn_store) are done
    int prefetched_il_ = -1;     ///< the attention layer whose first cold chunk is in kv_stage_[0] already
    int prefetched_m_ = 0;       ///< how many rows that chunk has
    void prefetch_first(int il, int64_t cold);
    // The cold rows of a call of few tokens, q8_0, while no call stages experts (idle_stage()): a queue of chunks of
    // kv_stage_rows() rows over the staging buffer's room (7 in 32 MiB) and kv_stage_'s two buffers (cold_feed.hpp).  The
    // draft block's rows come after the last layer's, and the first layer's after those.
    ColdFeed feed_;
    static constexpr int kFeedMost = 10;            ///< its buffers at most
    KvStage feed_buf_[kFeedMost];
    void *feed_ready_[kFeedMost] = {}, *feed_used_[kFeedMost] = {};   ///< a buffer's copy is through; what reads it is
    const uint8_t* feed_stage_ = nullptr;           ///< the staging buffer that they were made in
    bool reread_ = false;   ///< this layer's cold rows are read once more right after: by a window's other half or next token
    bool feed_open();
    void feed_copy(int b, const ColdFeed::Chunk& c, int from);
    float* part_out_ = nullptr;  ///< a streamed piece's output, per token (buf_rows_ * n_head * head_dim)
    float* part_ml_ = nullptr;   ///< a streamed piece's (max, sum) pairs: the running pair, then the piece's
    block_q4_0* q4_stage_k_ = nullptr;   ///< q4_0 rows written in one step, then dequantized into the ring
    block_q4_0* q4_stage_v_ = nullptr;
    int q4_stage_srows_ = 0;     ///< the rows those staging buffers hold

};

}  // namespace strata::fourgbvram
