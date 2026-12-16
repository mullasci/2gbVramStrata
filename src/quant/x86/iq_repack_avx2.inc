// src/quant/x86/iq_repack_avx2.inc - IQ2_XS and IQ3_XXS rows unpacked once (at load) into blocks whose values need no table
// lookups, and their dot products with Q8_K rows: each value the bits of dot_iq2_xs_q8_K_opt / dot_iq3_xxs_q8_K_opt (ggml's) over
// the packed rows.  Included by dot_avx2.cpp, inside namespace avx2.
//
// The packed blocks give each group of values by an index into a grid of words (IQ2_XS: 8 values a 9-bit index, IQ3_XXS: 4 values
// an 8-bit one) and a 7-bit index of their signs.  Fetching the words is most of the one-row kernels' time: on the ML350's
// Broadwell cores they read about as fast from L2 as from DRAM.  Unpacked, a value is its level's code and its sign bit, in the
// places a vector of 32 values wants them, and the kernel finds its value with one pshufb a vector.  (Four weight rows a call
// on the packed rows, with the grid words fetched by broadcast loads and blends or by gathers, gave the same bits and no speed.)
//
// Why the bits are the same.  The one-row kernels sum a block's products in eight int32 lanes: lane j holds, over the block's
// sub-blocks of 32 values, scale times grid value times signed q8 for values 4j..4j+3 of each sub-block.  Here each value is the
// grid byte the packed row gives it, each product the same maddubs of that byte by q8 with its sign flipped as sign_epi8 flips
// it ((q8 ^ m) - m: -(-128) is -128 both ways), and each madd the same scale, in the same lane.  Integer sums are exact, so the
// lanes are the same; then the float steps are the same: one fmadd a block of h2f(x.d) * y.d with the lanes as floats,
// hsum_float_8 and the final 0.125 (IQ2_XS) or 0.25 (IQ3_XXS).  The unpackers check that the grids' bytes take no more distinct
// values than a code holds (IQ2_XS 3 of 4, IQ3_XXS 8 of 8), and refuse otherwise.

// IQ2_XS unpacked: 106 bytes a block of 256 values.
struct block_iq2_xs_p {
    uint8_t lv[64];      // values 128j..128j+127: 32 bytes; byte k, bits 2q..2q+1: the level code of value k of sub-block 4j+q
    uint8_t sg[32];      // sub-block s (32 values): 4 bytes; value k's sign (1: negative) is bit k >> 2 of byte k & 3
    uint8_t scales[8];   // IQ2_XS's
    uint16_t d;          // IQ2_XS's
};
static_assert(sizeof(block_iq2_xs_p) == 106, "block_iq2_xs_p: 106 bytes");

// IQ3_XXS unpacked: 134 bytes a block of 256 values.
struct block_iq3_xxs_n {
    uint8_t qs[128];     // sub-blocks 2p and 2p+1: 32 bytes; byte k: value k of 2p in the low nibble, of 2p+1 in the high one;
                         // a nibble: the level code (0-7) and the sign (8: negative)
    uint8_t scales[4];   // the 4-bit ls of sub-block 2i in the low nibble of byte i, of 2i+1 in the high one
    uint16_t d;          // IQ3_XXS's
};
static_assert(sizeof(block_iq3_xxs_n) == 134, "block_iq3_xxs_n: 134 bytes");

// The distinct bytes of a grid in ascending order (at most `cap`, else 0), and each byte's code.
struct GridLevels {
    int n = 0;
    uint8_t value[16] = {};
    uint8_t code[256] = {};
    GridLevels(const uint8_t* bytes, size_t count, int cap) {
        bool seen[256] = {};
        for (size_t i = 0; i < count; ++i) seen[bytes[i]] = true;
        for (int v = 0; v < 256; ++v) {
            if (!seen[v]) continue;
            if (n == cap) { n = 0; return; }
            value[n] = (uint8_t) v;
            code[v] = (uint8_t) n++;
        }
    }
};
static const GridLevels& iq2xs_levels() {
    static const GridLevels g((const uint8_t*) iq2xs_grid, sizeof iq2xs_grid, 4);
    return g;
}
static const GridLevels& iq3xxs_levels() {
    static const GridLevels g((const uint8_t*) iq3xxs_grid, sizeof iq3xxs_grid, 8);
    return g;
}

// What unpacking a group of values takes, from the grids: its level codes and its signs where the unpacked block wants them.
struct Iq2xsUnpack {
    uint64_t lv[512];   // grid index -> byte t: the level code of value t
    uint32_t sg[256];   // full sign byte -> its bit t at bit 8 (t & 3) + (t >> 2)
    Iq2xsUnpack() {
        const GridLevels& L = iq2xs_levels();
        for (int i = 0; i < 512; ++i) {
            lv[i] = 0;
            for (int t = 0; t < 8; ++t) lv[i] |= (uint64_t) L.code[((const uint8_t*) &iq2xs_grid[i])[t]] << (8 * t);
        }
        for (int f = 0; f < 256; ++f) {
            sg[f] = 0;
            for (int t = 0; t < 8; ++t) sg[f] |= (uint32_t) ((f >> t) & 1) << (8 * (t & 3) + (t >> 2));
        }
    }
};

struct Iq3xxsUnpack {
    uint32_t lv[256];   // grid index -> byte t: the level code of value t
    uint32_t sg[16];    // four sign bits -> byte t: 8 where bit t is set
    uint8_t ks[128];    // 7-bit sign index -> its eight signs (keven_signs_q2xs) as bits, 1 where negative
    Iq3xxsUnpack() {
        const GridLevels& L = iq3xxs_levels();
        for (int i = 0; i < 256; ++i) {
            lv[i] = 0;
            for (int t = 0; t < 4; ++t) lv[i] |= (uint32_t) L.code[((const uint8_t*) &iq3xxs_grid[i])[t]] << (8 * t);
        }
        for (int m = 0; m < 16; ++m) {
            sg[m] = 0;
            for (int t = 0; t < 4; ++t) sg[m] |= (uint32_t) (((m >> t) & 1) * 8) << (8 * t);
        }
        for (int i = 0; i < 128; ++i) {
            ks[i] = 0;
            for (int t = 0; t < 8; ++t) ks[i] |= (uint8_t) ((keven_signs_q2xs[8 * i + t] < 0 ? 1 : 0) << t);
        }
    }
};

static bool repack_iq2_xs(const block_iq2_xs* x, block_iq2_xs_p* y, int64_t nb) {
    if (iq2xs_levels().n == 0) return false;
    static const Iq2xsUnpack T;
    for (int64_t i = 0; i < nb; ++i) {
        uint64_t lv[8] = {};
        uint32_t sg[8] = {};
        for (int g = 0; g < 32; ++g) {   // groups of 8 values: group g is values 8 (g % 4) .. of sub-block g / 4
            const uint32_t q = x[i].qs[g];
            const int s = g / 4, gg = g % 4;
            lv[4 * (s / 4) + gg] |= T.lv[q & 511] << (2 * (s % 4));
            const uint32_t s7 = q >> 9;
            const uint32_t full = s7 | ((uint32_t) (std::popcount(s7) & 1) << 7);   // the eighth sign makes the count even
            sg[s] |= T.sg[full] << (2 * gg);
        }
        block_iq2_xs_p o;
        std::memcpy(o.lv, lv, 64);
        std::memcpy(o.sg, sg, 32);
        std::memcpy(o.scales, x[i].scales, 8);
        o.d = x[i].d;
        std::memcpy(&y[i], &o, sizeof o);
    }
    return true;
}

static bool repack_iq3_xxs(const block_iq3_xxs* x, block_iq3_xxs_n* y, int64_t nb) {
    if (iq3xxs_levels().n == 0) return false;
    static const Iq3xxsUnpack T;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* q3 = x[i].qs;
        uint32_t qs[32] = {};
        block_iq3_xxs_n o;
        std::memset(o.scales, 0, sizeof o.scales);
        for (int s = 0; s < 8; ++s) {
            uint32_t a;
            std::memcpy(&a, q3 + QK_K / 4 + 4 * s, 4);
            o.scales[s / 2] |= (uint8_t) ((a >> 28) << (4 * (s & 1)));
            for (int j = 0; j < 8; ++j) {   // groups of 4 values: values 4j..4j+3 of sub-block s
                const uint32_t signs4 = (T.ks[(a >> (7 * (j / 2))) & 127] >> (4 * (j % 2))) & 15;
                qs[8 * (s / 2) + j] |= (T.lv[q3[8 * s + j]] | T.sg[signs4]) << (4 * (s & 1));
            }
        }
        std::memcpy(o.qs, qs, 128);
        o.d = x[i].d;
        std::memcpy(&y[i], &o, sizeof o);
    }
    return true;
}

static inline __m256i bcast64(const void* p) { return _mm256_castpd_si256(_mm256_broadcast_sd((const double*) p)); }
static inline __m256i bcast32i(const void* p) { return _mm256_castps_si256(_mm256_broadcast_ss((const float*) p)); }

struct IqUnpackedConsts {
    __m256i lut2, lut3, m3, m0f, seven, sel, one8, one32, m0f32, shifts;
    __m256i scm[8];   // IQ2_XS: pshufb masks, lanes 0-7 the low scale of sub-block i, lanes 8-15 its high one, as int16
    IqUnpackedConsts() {
        const GridLevels& l2 = iq2xs_levels();
        const GridLevels& l3 = iq3xxs_levels();
        alignas(32) uint8_t t2[32], t3[32], s[32];
        for (int k = 0; k < 32; ++k) {
            t2[k] = l2.value[k % 16 % 4];
            t3[k] = l3.value[k % 8];   // nibbles 8-15 (negative) have the same magnitude as 0-7
            s[k] = (uint8_t) (1u << (k >> 2));
        }
        lut2 = _mm256_load_si256((const __m256i*) t2);
        lut3 = _mm256_load_si256((const __m256i*) t3);
        sel = _mm256_load_si256((const __m256i*) s);
        for (int i = 0; i < 8; ++i) {
            alignas(32) uint8_t m[32];
            for (int b = 0; b < 16; b += 2) m[b] = (uint8_t) (2 * i), m[b + 1] = 0x80, m[16 + b] = (uint8_t) (2 * i + 1), m[17 + b] = 0x80;
            scm[i] = _mm256_load_si256((const __m256i*) m);
        }
        m3 = _mm256_set1_epi8(3);
        m0f = _mm256_set1_epi8(0x0F);
        one8 = _mm256_set1_epi8(1);
        seven = _mm256_set1_epi8(7);
        one32 = _mm256_set1_epi32(1);
        m0f32 = _mm256_set1_epi32(0x0F);
        shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    }
};

// The eight int32 lanes of one unpacked IQ2_XS block against q8: dot_iq2_xs_q8_K_opt's sumi1 + sumi2 for the packed block.
// (A four-row kernel of these blocks, the four rows' blocks in turn, read 2.0 GB/s a thread against this one's 3.1 at 10 threads
// on the ML350: four rows 848 bytes apart a block at a time are not a stream the core's prefetchers follow.  IQ3_XXS's rows of
// 512 values, two blocks, are; its four-row kernel is 3% faster than one row a call.)
static inline __m256i iq2xs_p_block(const block_iq2_xs_p& x, const int8_t* STRATA_RESTRICT q8, const IqUnpackedConsts& c) {
    // 2 s + 1 of the sixteen 4-bit scales, as bytes s0lo s0hi s1lo s1hi ..., the same in both lanes: the one-row kernel's
    // `scales`, which its get_scale_shuffle() spreads as scm[] does here
    const __m256i sv = bcast64(x.scales);
    __m256i sc = _mm256_unpacklo_epi8(_mm256_and_si256(sv, c.m0f), _mm256_and_si256(_mm256_srli_epi16(sv, 4), c.m0f));
    sc = _mm256_or_si256(_mm256_add_epi8(sc, sc), c.one8);
    __m256i sum = _mm256_setzero_si256();
    for (int j = 0; j < 2; ++j) {
        const __m256i v = _mm256_loadu_si256((const __m256i*) (x.lv + 32 * j));
        const __m256i lv[4] = {_mm256_and_si256(v, c.m3), _mm256_and_si256(_mm256_srli_epi16(v, 2), c.m3),
                               _mm256_and_si256(_mm256_srli_epi16(v, 4), c.m3), _mm256_and_si256(_mm256_srli_epi16(v, 6), c.m3)};
        __m256i p[4];
        for (int q = 0; q < 4; ++q) {
            const int s = 4 * j + q;
            const __m256i g = _mm256_shuffle_epi8(c.lut2, lv[q]);
            const __m256i m = _mm256_cmpeq_epi8(_mm256_and_si256(bcast32i(x.sg + 4 * s), c.sel), c.sel);
            const __m256i y = _mm256_loadu_si256((const __m256i*) (q8 + 32 * s));
            const __m256i ys = _mm256_sub_epi8(_mm256_xor_si256(y, m), m);
            p[q] = _mm256_madd_epi16(_mm256_maddubs_epi16(g, ys), _mm256_shuffle_epi8(sc, c.scm[s]));
        }
        sum = _mm256_add_epi32(sum, _mm256_add_epi32(_mm256_add_epi32(p[0], p[1]), _mm256_add_epi32(p[2], p[3])));
    }
    return sum;
}

// The same for an unpacked IQ3_XXS block: dot_iq3_xxs_q8_K_opt's sumi1 + sumi2 for the packed block.
static inline __m256i iq3xxs_n_block(const block_iq3_xxs_n& x, const int8_t* STRATA_RESTRICT q8, const IqUnpackedConsts& c) {
    // 2 ls + 1 of sub-block i in both 16-bit halves of dword i
    __m256i sc = _mm256_and_si256(_mm256_srlv_epi32(bcast32i(x.scales), c.shifts), c.m0f32);
    sc = _mm256_or_si256(_mm256_add_epi32(sc, sc), c.one32);
    sc = _mm256_or_si256(sc, _mm256_slli_epi32(sc, 16));
    __m256i sum = _mm256_setzero_si256();
    for (int p = 0; p < 4; ++p) {
        const __m256i v = _mm256_loadu_si256((const __m256i*) (x.qs + 32 * p));
        const __m256i lo = _mm256_and_si256(v, c.m0f), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), c.m0f);
        const __m256i mlo = _mm256_cmpgt_epi8(lo, c.seven), mhi = _mm256_cmpgt_epi8(hi, c.seven);
        const __m256i ylo = _mm256_loadu_si256((const __m256i*) (q8 + 64 * p));
        const __m256i yhi = _mm256_loadu_si256((const __m256i*) (q8 + 64 * p + 32));
        const __m256i plo = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_shuffle_epi8(c.lut3, lo), _mm256_sub_epi8(_mm256_xor_si256(ylo, mlo), mlo)),
            _mm256_permutevar8x32_epi32(sc, _mm256_set1_epi32(2 * p)));
        const __m256i phi = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_shuffle_epi8(c.lut3, hi), _mm256_sub_epi8(_mm256_xor_si256(yhi, mhi), mhi)),
            _mm256_permutevar8x32_epi32(sc, _mm256_set1_epi32(2 * p + 1)));
        sum = _mm256_add_epi32(sum, _mm256_add_epi32(plo, phi));
    }
    return sum;
}

static const IqUnpackedConsts& iq_unpacked_consts() {
    static const IqUnpackedConsts c;
    return c;
}

void dot_iq2_xs_p_q8_K(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const int nb = n / QK_K;
    const block_iq2_xs_p* STRATA_RESTRICT x = (const block_iq2_xs_p*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const IqUnpackedConsts& c = iq_unpacked_consts();
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i)
        acc = _mm256_fmadd_ps(_mm256_set1_ps(h2f(x[i].d) * y[i].d), _mm256_cvtepi32_ps(iq2xs_p_block(x[i], y[i].qs, c)), acc);
    *s = 0.125f * hsum_float_8(acc);
}

void dot_iq3_xxs_n_q8_K(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const int nb = n / QK_K;
    const block_iq3_xxs_n* STRATA_RESTRICT x = (const block_iq3_xxs_n*) vx;
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const IqUnpackedConsts& c = iq_unpacked_consts();
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i)
        acc = _mm256_fmadd_ps(_mm256_set1_ps(h2f(x[i].d) * y[i].d), _mm256_cvtepi32_ps(iq3xxs_n_block(x[i], y[i].qs, c)), acc);
    *s = 0.25f * hsum_float_8(acc);
}

void dot_iq3_xxs_n_q8_K_x4(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT vy) {
    const int nb = n / QK_K;
    const uint8_t* wb = (const uint8_t*) w_base;
    const block_iq3_xxs_n* rows[4] = {(const block_iq3_xxs_n*) (wb + 0 * row_bytes), (const block_iq3_xxs_n*) (wb + 1 * row_bytes),
                                      (const block_iq3_xxs_n*) (wb + 2 * row_bytes), (const block_iq3_xxs_n*) (wb + 3 * row_bytes)};
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*) vy;
    const IqUnpackedConsts& c = iq_unpacked_consts();
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const float yd = y[i].d;
        for (int r = 0; r < 4; ++r) {
            const block_iq3_xxs_n& x = rows[r][i];
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(h2f(x.d) * yd), _mm256_cvtepi32_ps(iq3xxs_n_block(x, y[i].qs, c)), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = 0.25f * hsum_float_8(acc[r]);
}
