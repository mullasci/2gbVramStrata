// src/quant/x86/iq_rows8_avx2.inc - one IQ2_XS, IQ2_S or IQ3_XXS weight row with three to eight Q8_K rows at once: a block is
// decoded once for all of them.  Each value is the bits of the one-row kernels (tests/quant/quant_selftest.cpp).  Included by
// dot_avx2.cpp, inside namespace avx2.
//
// From the PolyStrata project (<https://github.com/VecSzn/PolyStrata>, cpu_iq_avx2_8row.inc; MIT, its copyright line is in
// LICENSE): its decoders and loops for these three formats, without AVX-VNNI, on this layer's hsum_float_8().  On the ML350's
// Broadwell cores they take 11 to 40% less time than rows_by_four's kernels, from three rows on (docs/BENCH-2GB.md).
namespace rows8 {

inline uint16_t u16_le(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline uint32_t u32_le(const uint8_t* p) noexcept {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline uint64_t u64_le(const uint8_t* p) noexcept {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

// 32 sign bits -> 32 bytes of -1 (bit set) / +1, computed once per 32-value half and shared across all NT tokens.
inline __m256i sgn_vec(uint32_t m) noexcept {
    const __m256i bits = _mm256_shuffle_epi8(
        _mm256_set1_epi32(static_cast<int>(m)),
        _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    const __m256i sel = _mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
                                         1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
                                         1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
                                         1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80));
    const __m256i nz = _mm256_cmpeq_epi8(_mm256_and_si256(bits, sel), sel);
    return _mm256_or_si256(nz, _mm256_set1_epi8(1));
}

// Two 16-value scales for one 32-value half (IQ2_XS, IQ2_S): int16 lanes 0..7 = a, 8..15 = b.
inline __m256i sc16(int a, int b) noexcept {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16(static_cast<short>(a))),
                                   _mm_set1_epi16(static_cast<short>(b)), 1);
}

inline __m256i sc32(int s) noexcept {
    return _mm256_set1_epi16(static_cast<short>(s));
}

// Compile-time even-parity 8-byte sign table (identical to ggml's keven_signs_q2xs). Zero runtime constructor!
struct EvenSignsTable {
    uint64_t v[128];
    constexpr EvenSignsTable() : v{} {
        for (int i = 0; i < 128; ++i) {
            int par = 0;
            for (int k = 0; k < 7; ++k) par ^= (i >> k) & 1;
            const int s = i | (par << 7);
            uint64_t r = 0;
            for (int k = 0; k < 8; ++k) {
                r |= static_cast<uint64_t>(((s >> k) & 1) ? 0xFF : 0x01) << (8 * k);
            }
            v[i] = r;
        }
    }
};
static constexpr EvenSignsTable kEvenSigns{};
static_assert(kEvenSigns.v[0] == 0x0101010101010101ull && kEvenSigns.v[1] == 0xFF010101010101FFull,
              "kEvenSigns parity table mismatch");

inline void prefetch_ahead(const uint8_t* p) noexcept {
    _mm_prefetch(reinterpret_cast<const char*>(p + 2048), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(p + 2048 + 64), _MM_HINT_T0);
}

// 32 values of a block, 64 * j + 32 * half and on: the grid's bytes, their signs and scales.  TY: the GGUF's type number.
template <int TY> struct Fmt32;

template <> struct Fmt32<22> {  // IQ2_S (82 B)
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) noexcept {
        const uint8_t* qs = b + 2 + 8 * j + 4 * half;
        const uint8_t h = b[66 + 2 * j + half];
        g = _mm256_set_epi64x(
            static_cast<long long>(iq2s_grid[qs[3] | ((h << 2) & 0x300)]),
            static_cast<long long>(iq2s_grid[qs[2] | ((h << 4) & 0x300)]),
            static_cast<long long>(iq2s_grid[qs[1] | ((h << 6) & 0x300)]),
            static_cast<long long>(iq2s_grid[qs[0] | ((h << 8) & 0x300)]));
        sgn = sgn_vec(u32_le(b + 2 + 32 + 8 * j + 4 * half));
        const uint8_t sb = b[74 + 2 * j + half];
        sc = sc16(2 * (sb & 15) + 1, 2 * (sb >> 4) + 1);
    }
};

template <> struct Fmt32<18> {  // IQ3_XXS (98 B)
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static inline void decode(const uint8_t* b, int j, int half, __m256i& g, __m256i& sgn, __m256i& sc) noexcept {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        g = _mm256_set_epi32(static_cast<int>(iq3xxs_grid[q[7]]), static_cast<int>(iq3xxs_grid[q[6]]),
                             static_cast<int>(iq3xxs_grid[q[5]]), static_cast<int>(iq3xxs_grid[q[4]]),
                             static_cast<int>(iq3xxs_grid[q[3]]), static_cast<int>(iq3xxs_grid[q[2]]),
                             static_cast<int>(iq3xxs_grid[q[1]]), static_cast<int>(iq3xxs_grid[q[0]]));
        const uint32_t w = u32_le(b + 2 + 64 + 8 * j + 4 * half);
        sgn = _mm256_set_epi64x(static_cast<long long>(kEvenSigns.v[(w >> 21) & 127u]),
                                static_cast<long long>(kEvenSigns.v[(w >> 14) & 127u]),
                                static_cast<long long>(kEvenSigns.v[(w >> 7) & 127u]),
                                static_cast<long long>(kEvenSigns.v[w & 127u]));
        sc = sc32(2 * static_cast<int>(w >> 28) + 1);
    }
};

template <int TY, int NT>
inline void row_dot_generic(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) noexcept {
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + static_cast<size_t>(i) * Fmt32<TY>::bytes;
        prefetch_ahead(blk);
        __m256i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            for (int half = 0; half < 2; ++half) {
                __m256i g, sgn, sc;
                Fmt32<TY>::decode(blk, j, half, g, sgn, sc);
                const int off = 64 * j + 32 * half;
                for (int t = 0; t < NT; ++t) {
                    const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].qs + off));
                    const __m256i ys = _mm256_sign_epi8(yv, sgn);
                    acci[t] = _mm256_add_epi32(acci[t], _mm256_madd_epi16(_mm256_maddubs_epi16(g, ys), sc));
                }
            }
        }
        const float dx = h2f(u16_le(blk));
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(acci[t]), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = Fmt32<TY>::K * hsum_float_8(accf[t]);
}

// IQ2_XS (17) vectorized sign/scale decode (uses single int32 accumulator at NT >= 3 to stay inside 16 YMM registers).
static constexpr uint8_t kIq2xsBitSel[32] = {
    1, 2, 4, 8, 16, 32, 64, 0x80u, 1, 2, 4, 8, 16, 32, 64, 0x80u,
    1, 2, 4, 8, 16, 32, 64, 0x80u, 1, 2, 4, 8, 16, 32, 64, 0x80u};
static constexpr int8_t kIq2xsShufEven[32] = {
    0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2,
    4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6};
static constexpr int8_t kIq2xsShufOdd[32] = {
    8, 8, 8, 8, 8, 8, 8, 8, 10, 10, 10, 10, 10, 10, 10, 10,
    12, 12, 12, 12, 12, 12, 12, 12, 14, 14, 14, 14, 14, 14, 14, 14};
static constexpr uint8_t kIq2xsBitHelp[32] = {
    0x00u, 0x80u, 0x80u, 0x00u, 0x80u, 0x00u, 0x00u, 0x80u,
    0x80u, 0x00u, 0x00u, 0x80u, 0x00u, 0x80u, 0x80u, 0x00u,
    0x00u, 0x80u, 0x80u, 0x00u, 0x80u, 0x00u, 0x00u, 0x80u,
    0x80u, 0x00u, 0x00u, 0x80u, 0x00u, 0x80u, 0x80u, 0x00u};
static constexpr uint8_t kIq2xsScShuffle[128] = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
    6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
    8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
    10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
    12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13,
    14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15};

template <int NT>
inline void row_dot_iq2xs(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res) noexcept {
    const __m256i bsel = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kIq2xsBitSel));
    const __m256i shev = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kIq2xsShufEven));
    const __m256i shod = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kIq2xsShufOdd));
    const __m256i bhelp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kIq2xsBitHelp));
    const __m256i m511 = _mm256_set1_epi16(511);
    const __m128i m4 = _mm_set1_epi8(0xf);
    const __m128i m1 = _mm_set1_epi8(1);
    const __m256i one8 = _mm256_set1_epi8(1);

    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + static_cast<size_t>(i) * 74;
        prefetch_ahead(blk);
        __m128i st = _mm_set1_epi64x(static_cast<long long>(u64_le(blk + 66)));
        st = _mm_unpacklo_epi8(_mm_and_si128(st, m4), _mm_and_si128(_mm_srli_epi16(st, 4), m4));
        const __m128i scales = _mm_add_epi8(_mm_slli_epi16(st, 1), m1);

        constexpr int kAccs = (NT <= 2) ? 2 : 1;
        __m256i acc[NT][kAccs];
        for (int t = 0; t < NT; ++t) {
            acc[t][0] = _mm256_setzero_si256();
            if constexpr (kAccs == 2) acc[t][1] = _mm256_setzero_si256();
        }
        for (int jj = 0; jj < 2; ++jj) {
            const __m256i q2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 2 + 32 * jj));
            const __m256i p7 = _mm256_srli_epi16(q2, 9);
            const __m256i p3 = _mm256_srli_epi16(q2, 13);
            const __m256i fsb = _mm256_or_si256(p7, _mm256_shuffle_epi8(bhelp, _mm256_xor_si256(p7, p3)));
            const __m256i s01 = _mm256_broadcastsi128_si256(_mm256_castsi256_si128(fsb));
            const __m256i s23 = _mm256_broadcastsi128_si256(_mm256_extracti128_si256(fsb, 1));
            alignas(32) uint16_t gi[16];
            _mm256_store_si256(reinterpret_cast<__m256i*>(gi), _mm256_and_si256(q2, m511));
            for (int h = 0; h < 4; ++h) {
                const int H = 4 * jj + h;
                const __m256i g = _mm256_set_epi64x(static_cast<long long>(iq2xs_grid[gi[4 * h + 3]]),
                                                    static_cast<long long>(iq2xs_grid[gi[4 * h + 2]]),
                                                    static_cast<long long>(iq2xs_grid[gi[4 * h + 1]]),
                                                    static_cast<long long>(iq2xs_grid[gi[4 * h + 0]]));
                const __m256i sb = _mm256_shuffle_epi8(h < 2 ? s01 : s23, (h & 1) ? shod : shev);
                const __m256i sgn = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sb, bsel), bsel), one8);
                const __m256i sc = _mm256_cvtepi8_epi16(
                    _mm_shuffle_epi8(scales, _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq2xsScShuffle) + H)));
                const int off = 128 * jj + 32 * h;
                const int ai = (kAccs == 2) ? (h & 1) : 0;
                for (int t = 0; t < NT; ++t) {
                    const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[t][i].qs + off));
                    const __m256i ys = _mm256_sign_epi8(yv, sgn);
                    acc[t][ai] = _mm256_add_epi32(acc[t][ai], _mm256_madd_epi16(_mm256_maddubs_epi16(g, ys), sc));
                }
            }
        }
        const float dx = h2f(u16_le(blk));
        for (int t = 0; t < NT; ++t) {
            const __m256i tot = (kAccs == 2) ? _mm256_add_epi32(acc[t][0], acc[t][1]) : acc[t][0];
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(tot), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = 0.125f * hsum_float_8(accf[t]);
}

template <int TY, int NT>
void rows_nt(int n, float* s, const void* w, const void* const* a) noexcept {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = static_cast<const block_q8_K*>(a[t]);
    if constexpr (TY == 17) row_dot_iq2xs<NT>(static_cast<const uint8_t*>(w), n / QK_K, y, s);
    else row_dot_generic<TY, NT>(static_cast<const uint8_t*>(w), n / QK_K, y, s);
}

}  // namespace rows8

// one or two rows with the kernels there were (Two, One), more of them up to eight at a time
template <int TY, void (*Two)(int, float*, const void*, const void* const*), void (*One)(int, float*, const void*, const void*)>
void rows_iq_by_eight(int n, int rows, float* s, const void* w, const void* const* a) {
    for (int t = 0; t < rows;) {
        const int m = rows - t < 8 ? rows - t : 8;
        switch (m) {
        case 1: One(n, s + t, w, a[t]); break;
        case 2: Two(n, s + t, w, a + t); break;
        case 3: rows8::rows_nt<TY, 3>(n, s + t, w, a + t); break;
        case 4: rows8::rows_nt<TY, 4>(n, s + t, w, a + t); break;
        case 5: rows8::rows_nt<TY, 5>(n, s + t, w, a + t); break;
        case 6: rows8::rows_nt<TY, 6>(n, s + t, w, a + t); break;
        case 7: rows8::rows_nt<TY, 7>(n, s + t, w, a + t); break;
        default: rows8::rows_nt<TY, 8>(n, s + t, w, a + t); break;
        }
        t += m;
    }
}
