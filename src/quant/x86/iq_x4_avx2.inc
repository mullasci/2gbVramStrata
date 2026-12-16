// src/quant/x86/iq_x4_avx2.inc - IQ2_XS and IQ3_XXS, four weight rows against one activation row (DotX4Fn), each value the bits
// of the one-row kernel (dot_iq2_xs_q8_K_opt, dot_iq3_xxs_q8_K_opt: ggml's).  Included by dot_avx2.cpp, inside namespace avx2.
//
// Why they give the same bits.  The one-row kernels sum a block's products in eight int32 lanes: lane j holds, over the block's
// sub-blocks of 32 values, scale times grid value times signed q8 for values 4j..4j+3 of each sub-block.  Integer sums are exact, so
// any order of the same products gives the same lane values; then the float steps are the same: one fmadd a block of
// h2f(x.d) * y.d with the lanes as floats, hsum_float_8 and the final 0.125 (IQ2_XS) or 0.25 (IQ3_XXS).  Each product is the same
// instruction on the same bytes (maddubs of the grid bytes by sign_epi8(q8, +-1), madd by 2 ls + 1).
//
// Why they are faster on a Haswell or Broadwell core.  The one-row kernels build each grid vector from table words with vpinsrq /
// vpinsrd and vinserti128 (or vmovq from a general register), all on port 5, the core's only shuffle port: about 90 port-5 uops a
// block of IQ2_XS.  Here a grid word is loaded by a broadcast from memory (vbroadcastsd / vbroadcastss, a load-port uop only) and
// the words are joined by vpblendd (ports 0, 1, 5): the "_bc" kernels.  The "_ga" kernels fetch them with AVX2 gathers instead.  A
// block's sixteen scale words are one pshufb each from a vector made once a block, and the activation row's bytes are loaded
// once for the four rows.

static inline __m256i bcast64(const void* p) { return _mm256_castpd_si256(_mm256_broadcast_sd((const double*) p)); }
static inline uint64_t load64(const void* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
static inline uint32_t load32(const void* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }

// The four grid words of w's four 16-bit fields (each already 9 bits: a grid index), as one vector, the first field's lowest.
static inline __m256i iq2xs_grid4_bc(uint64_t w) {
    const __m256i a = bcast64(iq2xs_grid + (w & 0xFFFF));
    const __m256i b = bcast64(iq2xs_grid + ((w >> 16) & 0xFFFF));
    const __m256i c = bcast64(iq2xs_grid + ((w >> 32) & 0xFFFF));
    const __m256i d = bcast64(iq2xs_grid + (w >> 48));
    return _mm256_blend_epi32(_mm256_blend_epi32(a, b, 0x0C), _mm256_blend_epi32(c, d, 0xC0), 0xF0);
}

// The same for the four 16-bit fields at q, by a gather.
static inline __m256i iq2xs_grid4_ga(const uint16_t* q) {
    const __m256i idx = _mm256_and_si256(_mm256_cvtepu16_epi64(_mm_loadl_epi64((const __m128i*) q)), _mm256_set1_epi64x(511));
    return _mm256_i64gather_epi64((const long long*) iq2xs_grid, idx, 8);
}

struct Iq2xsConsts {
    __m256i bit_helper, bitsel, shuf1, shuf2, mone, m0f, one8;
    __m256i scm[8];   // pshufb masks: lanes 0-7 the low scale of sub-block i, lanes 8-15 its high one, as int16
    Iq2xsConsts() {
        static const uint8_t k_bit_helper[32] = {
            0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00,
            0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00,
        };
        bit_helper = _mm256_loadu_si256((const __m256i*) k_bit_helper);
        bitsel = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
        shuf1 = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6);
        shuf2 = _mm256_setr_epi8(8, 8, 8, 8, 8, 8, 8, 8, 10, 10, 10, 10, 10, 10, 10, 10, 12, 12, 12, 12, 12, 12, 12, 12, 14, 14, 14,
                                 14, 14, 14, 14, 14);
        mone = _mm256_set1_epi8(1);
        m0f = _mm256_set1_epi8(0x0F);
        one8 = _mm256_set1_epi8(1);
        for (int i = 0; i < 8; ++i) {
            alignas(32) uint8_t m[32];
            for (int b = 0; b < 16; b += 2) m[b] = (uint8_t) (2 * i), m[b + 1] = 0x80, m[16 + b] = (uint8_t) (2 * i + 1), m[17 + b] = 0x80;
            scm[i] = _mm256_load_si256((const __m256i*) m);
        }
    }
};

// The full sign bytes (seven stored bits and the parity bit) of the eight groups at q, at the even bytes of each 128-bit lane, the
// same in both lanes: dot_iq2_xs_q8_K_opt's full_signs_1 / full_signs_2.
static inline __m256i iq2xs_full_signs(const uint16_t* q, const Iq2xsConsts& k) {
    const __m256i qa = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) q));
    const __m256i psb = _mm256_srli_epi16(qa, 9);
    const __m256i odd = _mm256_shuffle_epi8(k.bit_helper, _mm256_xor_si256(psb, _mm256_srli_epi16(qa, 13)));
    return _mm256_or_si256(psb, odd);
}

static inline __m256i iq2xs_make_signs(__m256i fs, __m256i shuf, const Iq2xsConsts& k) {
    const __m256i s0 = _mm256_shuffle_epi8(fs, shuf);
    return _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(s0, k.bitsel), k.bitsel), k.mone);
}

// The eight int32 lanes of one IQ2_XS block against the activation bytes q8: dot_iq2_xs_q8_K_opt's sumi1 + sumi2.
template <bool Gather>
static inline __m256i iq2xs_block(const block_iq2_xs& x, const int8_t* STRATA_RESTRICT q8, const Iq2xsConsts& k) {
    // 2 s + 1 of the sixteen 4-bit scales, as bytes s0lo s0hi s1lo s1hi ..., the same in both lanes
    const __m256i sv = bcast64(x.scales);
    __m256i sc = _mm256_unpacklo_epi8(_mm256_and_si256(sv, k.m0f), _mm256_and_si256(_mm256_srli_epi16(sv, 4), k.m0f));
    sc = _mm256_or_si256(_mm256_add_epi8(sc, sc), k.one8);
    __m256i sum = _mm256_setzero_si256();
    for (int j = 0; j < 2; ++j) {   // 128 values: sixteen groups of eight
        const uint16_t* q2 = x.qs + 16 * j;
        __m256i g1, g2, g3, g4;
        if (Gather) {
            g1 = iq2xs_grid4_ga(q2 + 0);
            g2 = iq2xs_grid4_ga(q2 + 4);
            g3 = iq2xs_grid4_ga(q2 + 8);
            g4 = iq2xs_grid4_ga(q2 + 12);
        } else {
            const uint64_t m = 0x01FF01FF01FF01FFull;
            g1 = iq2xs_grid4_bc(load64(q2 + 0) & m);
            g2 = iq2xs_grid4_bc(load64(q2 + 4) & m);
            g3 = iq2xs_grid4_bc(load64(q2 + 8) & m);
            g4 = iq2xs_grid4_bc(load64(q2 + 12) & m);
        }
        const __m256i fs1 = iq2xs_full_signs(q2, k);
        const __m256i fs2 = iq2xs_full_signs(q2 + 8, k);
        const __m256i q8s_1 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 + 128 * j + 0)), iq2xs_make_signs(fs1, k.shuf1, k));
        const __m256i q8s_2 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 + 128 * j + 32)), iq2xs_make_signs(fs1, k.shuf2, k));
        const __m256i q8s_3 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 + 128 * j + 64)), iq2xs_make_signs(fs2, k.shuf1, k));
        const __m256i q8s_4 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 + 128 * j + 96)), iq2xs_make_signs(fs2, k.shuf2, k));
        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(g1, q8s_1), _mm256_shuffle_epi8(sc, k.scm[4 * j + 0]));
        const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(g2, q8s_2), _mm256_shuffle_epi8(sc, k.scm[4 * j + 1]));
        const __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(g3, q8s_3), _mm256_shuffle_epi8(sc, k.scm[4 * j + 2]));
        const __m256i p4 = _mm256_madd_epi16(_mm256_maddubs_epi16(g4, q8s_4), _mm256_shuffle_epi8(sc, k.scm[4 * j + 3]));
        sum = _mm256_add_epi32(sum, _mm256_add_epi32(_mm256_add_epi32(p1, p2), _mm256_add_epi32(p3, p4)));
    }
    return sum;
}

template <bool Gather>
void dot_iq2_xs_q8_K_x4(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);
    const int nb = n / QK_K;
    const uint8_t* wb = (const uint8_t*) w_base;
    const block_iq2_xs* rows[4] = {(const block_iq2_xs*) (wb + 0 * row_bytes), (const block_iq2_xs*) (wb + 1 * row_bytes),
                                   (const block_iq2_xs*) (wb + 2 * row_bytes), (const block_iq2_xs*) (wb + 3 * row_bytes)};
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    static const Iq2xsConsts k;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const float yd = y[i].d;
        for (int r = 0; r < 4; ++r) {
            const block_iq2_xs& x = rows[r][i];
            const __m256i s = iq2xs_block<Gather>(x, y[i].qs, k);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(h2f(x.d) * yd), _mm256_cvtepi32_ps(s), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = 0.125f * hsum_float_8(acc[r]);
}

// ---- IQ3_XXS ----

static inline __m256i bcast32(const void* p) { return _mm256_castps_si256(_mm256_broadcast_ss((const float*) p)); }

// The eight grid words of w's eight bytes (grid indices), the first byte's lowest.
static inline __m256i iq3xxs_grid8_bc(uint64_t w) {
    const __m256i e0 = bcast32(iq3xxs_grid + (w & 0xFF)), e1 = bcast32(iq3xxs_grid + ((w >> 8) & 0xFF));
    const __m256i e2 = bcast32(iq3xxs_grid + ((w >> 16) & 0xFF)), e3 = bcast32(iq3xxs_grid + ((w >> 24) & 0xFF));
    const __m256i e4 = bcast32(iq3xxs_grid + ((w >> 32) & 0xFF)), e5 = bcast32(iq3xxs_grid + ((w >> 40) & 0xFF));
    const __m256i e6 = bcast32(iq3xxs_grid + ((w >> 48) & 0xFF)), e7 = bcast32(iq3xxs_grid + (w >> 56));
    const __m256i a = _mm256_blend_epi32(_mm256_blend_epi32(e0, e1, 0x02), _mm256_blend_epi32(e2, e3, 0x08), 0x0C);
    const __m256i b = _mm256_blend_epi32(_mm256_blend_epi32(e4, e5, 0x20), _mm256_blend_epi32(e6, e7, 0x80), 0xC0);
    return _mm256_blend_epi32(a, b, 0xF0);
}

static inline __m256i iq3xxs_grid8_ga(const uint8_t* q3) {
    return _mm256_i32gather_epi32((const int*) iq3xxs_grid, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) q3)), 4);
}

// The +-1 bytes of the four 7-bit sign indices in a's low 28 bits, the first one's lowest.
static inline __m256i iq3xxs_signs4_bc(uint32_t a) {
    const uint64_t* s64 = (const uint64_t*) keven_signs_q2xs;
    const __m256i s0 = bcast64(s64 + (a & 127)), s1 = bcast64(s64 + ((a >> 7) & 127));
    const __m256i s2 = bcast64(s64 + ((a >> 14) & 127)), s3 = bcast64(s64 + ((a >> 21) & 127));
    return _mm256_blend_epi32(_mm256_blend_epi32(s0, s1, 0x0C), _mm256_blend_epi32(s2, s3, 0xC0), 0xF0);
}

static inline __m256i iq3xxs_signs4_ga(const uint8_t* gas) {
    const __m128i a = _mm_castps_si128(_mm_broadcast_ss((const float*) gas));
    const __m128i idx = _mm_and_si128(_mm_srlv_epi32(a, _mm_setr_epi32(0, 7, 14, 21)), _mm_set1_epi32(127));
    return _mm256_i32gather_epi64((const long long*) keven_signs_q2xs, idx, 8);
}

// The eight int32 lanes of one IQ3_XXS block against q8: dot_iq3_xxs_q8_K_opt's sumi1 + sumi2.
template <bool Gather>
static inline __m256i iq3xxs_block(const block_iq3_xxs& x, const int8_t* STRATA_RESTRICT q8) {
    const uint8_t* STRATA_RESTRICT q3 = x.qs;
    const uint8_t* STRATA_RESTRICT gas = x.qs + QK_K / 4;
    // 2 ls + 1 of the eight sub-blocks, in both 16-bit halves of dword i
    __m256i sc = _mm256_srli_epi32(_mm256_loadu_si256((const __m256i*) gas), 28);
    sc = _mm256_or_si256(_mm256_add_epi32(sc, sc), _mm256_set1_epi32(1));
    sc = _mm256_or_si256(sc, _mm256_slli_epi32(sc, 16));
    __m256i sum = _mm256_setzero_si256();
    for (int s = 0; s < 8; s += 2) {   // two sub-blocks of 32 values
        const __m256i g1 = Gather ? iq3xxs_grid8_ga(q3 + 8 * s) : iq3xxs_grid8_bc(load64(q3 + 8 * s));
        const __m256i g2 = Gather ? iq3xxs_grid8_ga(q3 + 8 * s + 8) : iq3xxs_grid8_bc(load64(q3 + 8 * s + 8));
        const __m256i s1 = Gather ? iq3xxs_signs4_ga(gas + 4 * s) : iq3xxs_signs4_bc(load32(gas + 4 * s));
        const __m256i s2 = Gather ? iq3xxs_signs4_ga(gas + 4 * s + 4) : iq3xxs_signs4_bc(load32(gas + 4 * s + 4));
        const __m256i q8s_1 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 + 32 * s)), s1);
        const __m256i q8s_2 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 + 32 * s + 32)), s2);
        const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(g1, q8s_1), _mm256_permutevar8x32_epi32(sc, _mm256_set1_epi32(s)));
        const __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(g2, q8s_2), _mm256_permutevar8x32_epi32(sc, _mm256_set1_epi32(s + 1)));
        sum = _mm256_add_epi32(sum, _mm256_add_epi32(p1, p2));
    }
    return sum;
}

template <bool Gather>
void dot_iq3_xxs_q8_K_x4(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT vy) {
    assert(n % QK_K == 0);
    const int nb = n / QK_K;
    const uint8_t* wb = (const uint8_t*) w_base;
    const block_iq3_xxs* rows[4] = {(const block_iq3_xxs*) (wb + 0 * row_bytes), (const block_iq3_xxs*) (wb + 1 * row_bytes),
                                    (const block_iq3_xxs*) (wb + 2 * row_bytes), (const block_iq3_xxs*) (wb + 3 * row_bytes)};
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const float yd = y[i].d;
        for (int r = 0; r < 4; ++r) {
            const block_iq3_xxs& x = rows[r][i];
            const __m256i s = iq3xxs_block<Gather>(x, y[i].qs);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(h2f(x.d) * yd), _mm256_cvtepi32_ps(s), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = 0.25f * hsum_float_8(acc[r]);
}
