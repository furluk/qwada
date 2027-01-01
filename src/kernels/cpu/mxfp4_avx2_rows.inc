// src/kernels/cpu/mxfp4_avx2_rows.inc - MXFP4 expert rows against Q8_0 activations, several tokens at once, in 256-bit
// lanes. Included by mxfp4_avx2.cpp (QWADA_MXFP4_VNNI 0) and mxfp4_avx2_vnni.cpp (QWADA_MXFP4_VNNI 1: vpdpbusd).
//
// A unit is read in the order of its bytes: a step of 4 blocks of every row, then the next step, the rows' sums kept between.
// Each block is decoded once for all NT tokens using unsigned weights shifted by +12 (kvalues_mxfp4 + 12 in [0..24]) paired
// with a precomputed -12 * sum(y) four-wise seed per token block, avoiding per-element sign flips. The sums are those of
// ggml_vec_dot_mxfp4_q8_0 bit for bit: same int32 sums per block, same d_y * e8m0_half scale, same chains over the even and
// the odd blocks, and same final hsum8(accum1 + accum2).

namespace qwada::kernels::cpu {
namespace {

struct E8M0HalfLut {
    float v[256];
    constexpr E8M0HalfLut() : v{} {
        for (uint32_t x = 0; x < 256; ++x) {
            const uint32_t bits = x < 2 ? (0x00200000u << x) : ((x - 1u) << 23);
            v[x] = std::bit_cast<float>(bits);
        }
    }
};
constexpr E8M0HalfLut kE8m0Lut{};

// kvalues_mxfp4 + 12 in [0..24], duplicated across both 128-bit lanes for 256-bit vpshufb.
// For any y in [-128, 127], 2 * 24 * 128 = 6144 <= 32767 so vpmaddubsw never saturates.
alignas(32) constexpr uint8_t kValuesU8[32] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};

// Low 128-bit lane extracts low nibbles (shift 0), high 128-bit lane extracts high nibbles (shift 4).
alignas(32) constexpr int32_t kNibbleShift[8] = {0, 0, 0, 0, 4, 4, 4, 4};

constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;
constexpr int kMaxHalfBlks = kMaxT * kMaxN / (2 * QK_MXFP4);

// Pre-unpacked Q8_0 block (32 values) per token: quantized bytes and -12 * four-wise byte sums.
struct alignas(32) TokBlk {
    __m256i y;
    __m256i seed;
};

// Even blocks (2*ip) and odd blocks (2*ip + 1) sit in separate contiguous halves for sequential streaming.
struct alignas(32) TokBuf {
    TokBlk even[kMaxHalfBlks];
    TokBlk odd[kMaxHalfBlks];
    float d_even[kMaxHalfBlks];
    float d_odd[kMaxHalfBlks];
};

TokBuf* tok_buf() {
    alignas(32) static thread_local TokBuf buf;
    return &buf;
}

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

inline float hsum8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

constexpr int kUnitRows = 32, kStepBlks = 4;
constexpr size_t kPrefetchAhead = 2048;   // bytes ahead of the reads
constexpr int kMostStepT = 3;             // tokens whose sums two registers each hold

inline __m256i decode_blk(const uint8_t* q, const __m256i values, const __m256i m4b, const __m256i nibble) {
    const __m256i bits = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) q));
    return _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srlv_epi32(bits, nibble), m4b));
}

template <int NT>
inline void prep_tokens(const block_q8_0* const* y, int npairs, TokBuf* tb) {
    const __m256i bias = _mm256_set1_epi8(12);
#if QWADA_MXFP4_VNNI
    const __m256i zero = _mm256_setzero_si256();
#else
    const __m256i neg_ones = _mm256_set1_epi16(-1);
#endif
    for (int ip = 0; ip < npairs; ++ip) {
        TokBlk* de = tb->even + (size_t) ip * NT;
        TokBlk* dod = tb->odd + (size_t) ip * NT;
        float* fe = tb->d_even + (size_t) ip * NT;
        float* fo = tb->d_odd + (size_t) ip * NT;
        for (int t = 0; t < NT; ++t) {
            const __m256i q0 = _mm256_loadu_si256((const __m256i*) y[t][2 * ip + 0].qs);
            const __m256i q1 = _mm256_loadu_si256((const __m256i*) y[t][2 * ip + 1].qs);
            de[t].y = q0;
            dod[t].y = q1;
#if QWADA_MXFP4_VNNI
            de[t].seed = _mm256_sub_epi32(zero, _mm256_dpbusd_avx_epi32(zero, bias, q0));
            dod[t].seed = _mm256_sub_epi32(zero, _mm256_dpbusd_avx_epi32(zero, bias, q1));
#else
            de[t].seed = _mm256_madd_epi16(_mm256_maddubs_epi16(bias, q0), neg_ones);
            dod[t].seed = _mm256_madd_epi16(_mm256_maddubs_epi16(bias, q1), neg_ones);
#endif
            fe[t] = h2f(y[t][2 * ip + 0].d);
            fo[t] = h2f(y[t][2 * ip + 1].d);
        }
    }
}

// sum[t] += the block's product with token t's.
template <int NT>
inline void add_block(const uint8_t* q, uint8_t e, const TokBlk* tk, const float* td, __m256* sum) {
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if !QWADA_MXFP4_VNNI
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    const __m256i wu = decode_blk(q, values, m4b, nibble);
    const __m256 sv = _mm256_broadcast_ss(&kE8m0Lut.v[e]);
    for (int t = 0; t < NT; ++t) {
#if QWADA_MXFP4_VNNI
        const __m256i p = _mm256_dpbusd_avx_epi32(tk[t].seed, wu, tk[t].y);
#else
        const __m256i p = _mm256_add_epi32(tk[t].seed, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, tk[t].y), ones));
#endif
        sum[t] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_broadcast_ss(td + t), sv), _mm256_cvtepi32_ps(p), sum[t]);
    }
}

// Rows [a, b) of a unit, `codes` and `scales` its two parts; what is read next ends at `end`. Few tokens: a step of every row
// after the other, in the order of the bytes, the sums kept between.
template <int NT>
inline void unit_by_steps(const uint8_t* q, const uint8_t* e, const uint8_t* end, int steps, const TokBuf* tb, int a, int b,
                          float (*res)[kMaxT]) {
    __m256 acc[kUnitRows][2][NT];
    for (int r = a; r < b; ++r)
        for (int t = 0; t < NT; ++t) acc[r][0][t] = acc[r][1][t] = _mm256_setzero_ps();
    for (int s = 0; s < steps; ++s, e += kUnitRows * kStepBlks, q += kUnitRows * kStepBlks * 16)
        for (int r = a; r < b; ++r) {
            const uint8_t *qr = q + (size_t) r * kStepBlks * 16, *er = e + (size_t) r * kStepBlks;
            if (qr + kPrefetchAhead < end) _mm_prefetch((const char*) qr + kPrefetchAhead, _MM_HINT_T0);
            for (int h = 0; h < 2; ++h) {   // the even blocks, the odd ones
                const TokBlk* tk = (h ? tb->odd : tb->even) + (size_t) s * 2 * NT;
                const float* td = (h ? tb->d_odd : tb->d_even) + (size_t) s * 2 * NT;
                __m256 sum[NT];
                for (int t = 0; t < NT; ++t) sum[t] = acc[r][h][t];
                add_block<NT>(qr + 16 * h, er[h], tk, td, sum);
                add_block<NT>(qr + 16 * h + 32, er[h + 2], tk + NT, td + NT, sum);
                for (int t = 0; t < NT; ++t) acc[r][h][t] = sum[t];
            }
        }
    for (int r = a; r < b; ++r)
        for (int t = 0; t < NT; ++t) res[r][t] = hsum8(_mm256_add_ps(acc[r][0][t], acc[r][1][t]));
}

// More tokens: a row after the other, its even blocks, then its odd ones, the sums in registers. The next unit is fetched meanwhile.
template <int NT>
inline void unit_by_rows(const uint8_t* q, const uint8_t* e, const uint8_t* end, int steps, const TokBuf* tb, int a, int b,
                         float (*res)[kMaxT]) {
    const size_t unit = (size_t) kUnitRows * kStepBlks * 17 * steps, share = (unit / kUnitRows + 63) / 64 * 64;
    for (int r = a; r < b; ++r) {
        const uint8_t* next = e + unit + (size_t) r * share;
        for (const uint8_t* stop = std::min(next + share, std::min(end, e + 2 * unit)); next < stop; next += 64)
            _mm_prefetch((const char*) next, _MM_HINT_T0);
        __m256 acc[2][NT];
        for (int h = 0; h < 2; ++h) {
            const uint8_t *qr = q + (size_t) r * kStepBlks * 16 + 16 * h, *er = e + (size_t) r * kStepBlks + h;
            const TokBlk* tk = h ? tb->odd : tb->even;
            const float* td = h ? tb->d_odd : tb->d_even;
            __m256 sum[NT];
            for (int t = 0; t < NT; ++t) sum[t] = _mm256_setzero_ps();
            for (int s = 0; s < steps; ++s) {
                add_block<NT>(qr, er[0], tk, td, sum);
                add_block<NT>(qr + 32, er[2], tk + NT, td + NT, sum);
                qr += kUnitRows * kStepBlks * 16, er += kUnitRows * kStepBlks, tk += 2 * NT, td += 2 * NT;
            }
            for (int t = 0; t < NT; ++t) acc[h][t] = sum[t];
        }
        for (int t = 0; t < NT; ++t) res[r][t] = hsum8(_mm256_add_ps(acc[0][t], acc[1][t]));
    }
}

template <int NT>
void rows_all(const uint8_t* units, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    TokBuf* tb = tok_buf();
    prep_tokens<NT>(y, n / (2 * QK_MXFP4), tb);
    const int steps = n / (kStepBlks * QK_MXFP4);
    const size_t scales = (size_t) kUnitRows * kStepBlks * steps, unit = scales * 17;
    const uint8_t* const end = units + (size_t) ((r1 - 1) / kUnitRows + 1) * unit;
    float res[kUnitRows][kMaxT];
    for (int r = r0; r < r1;) {
        const int a = r % kUnitRows, b = std::min(kUnitRows, a + r1 - r);
        const uint8_t* e = units + (size_t) (r / kUnitRows) * unit;
        if constexpr (NT <= kMostStepT) unit_by_steps<NT>(e + scales, e, end, steps, tb, a, b, res);
        else unit_by_rows<NT>(e + scales, e, end, steps, tb, a, b, res);
        for (int t = 0; t < NT; ++t)
            for (int i = a; i < b; ++i) out[t][r - a + i] = res[i][t];
        r += b - a;
    }
}

}  // namespace

void QWADA_MXFP4_EXPORT(mxfp4_units_rows)(const uint8_t* units, int n, const void* const* act, int nt,
                                              float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (k) {
            case 1: rows_all<1>(units, n, a, o, r0, r1); break;
            case 2: rows_all<2>(units, n, a, o, r0, r1); break;
            case 3: rows_all<3>(units, n, a, o, r0, r1); break;
            case 4: rows_all<4>(units, n, a, o, r0, r1); break;
            case 5: rows_all<5>(units, n, a, o, r0, r1); break;
            case 6: rows_all<6>(units, n, a, o, r0, r1); break;
            case 7: rows_all<7>(units, n, a, o, r0, r1); break;
            case 8: rows_all<8>(units, n, a, o, r0, r1); break;
        }
    }
}

}  // namespace qwada::kernels::cpu
