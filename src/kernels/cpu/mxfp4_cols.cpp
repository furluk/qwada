// src/kernels/cpu/mxfp4_cols.cpp - see mxfp4_cols.hpp. A row's sum keeps the row kernels' order: a chain for the even blocks and
// one for the odd ones, eight lanes each, lane j the exact integer sum of the block's values 4 j .. 4 j + 3. A lane whose
// inputs are all zero would add zero, so it is left out.
#include "qwada/kernels/cpu/mxfp4_cols.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "qwada/ggml/ggml_common.h"

#include <immintrin.h>

#include <bit>
#include <cstring>

#include "qwada/kernels/cpu/expert_layout.hpp"

namespace qwada::kernels::cpu {
namespace {

constexpr int kUnit = kMxfp4ColsUnit;
constexpr int kAhead = 16;   // active columns fetched ahead

alignas(32) constexpr uint8_t kCodes[32] = {   // twice the E2M1 values, plus 12
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};

size_t unit_bytes(int n_in) { return (size_t) n_in / 32 * kUnit + (size_t) n_in * (kUnit / 2); }

float half_scale(uint32_t e) { return std::bit_cast<float>(e < 2 ? 0x00200000u << e : (e - 1u) << 23); }

// d times half the unit's scales
void scales(const uint8_t* e, float d, float* s) {
    const __m256 dv = _mm256_set1_ps(d);
    const __m256i one = _mm256_set1_epi32(1);
    for (int r = 0; r < kUnit; r += 8) {
        const __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (e + r)));
        __m256 h = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(v, one), 23));
        if (_mm256_movemask_epi8(_mm256_cmpgt_epi32(_mm256_set1_epi32(2), v)) != 0) {
            alignas(32) float t[8];
            for (int i = 0; i < 8; ++i) t[i] = half_scale(e[r + i]);
            h = _mm256_load_ps(t);
        }
        _mm256_store_ps(s + r, _mm256_mul_ps(dv, h));
    }
}

inline __m256i codes(const uint8_t* p, __m256i table, __m256i low, __m256i shift) {
    const __m256i b = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) p));
    return _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srlv_epi32(b, shift), low));
}

inline void add8(float* acc, const float* s, __m128i p) {
    _mm256_store_ps(acc, _mm256_fmadd_ps(_mm256_load_ps(s), _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(p)), _mm256_load_ps(acc)));
}

// acc[r] += s[r] (the N columns' codes at `c` . y) over a unit
template <int N>
void lane(const uint8_t* const* c, const int8_t* y, const float* s, float* acc) {
    const __m256i table = _mm256_load_si256((const __m256i*) kCodes), low = _mm256_set1_epi8(0x0f);
    const __m256i shift = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    const auto pair = [&](int i) { return _mm256_set1_epi16((int16_t) ((uint8_t) y[i] | (i + 1 < N ? (uint8_t) y[i + 1] : 0) << 8)); };
    int sum = 0;
    for (int i = 0; i < N; ++i) sum += y[i];
    const __m256i bias = _mm256_set1_epi16((int16_t) (12 * sum)), ya = pair(0), yb = N > 2 ? pair(2) : _mm256_setzero_si256();
    for (int r = 0; r < kUnit; r += 32) {
        const __m256i u0 = codes(c[0] + r / 2, table, low, shift);
        const __m256i u1 = N > 1 ? codes(c[1] + r / 2, table, low, shift) : _mm256_setzero_si256();
        __m256i lo = _mm256_maddubs_epi16(_mm256_unpacklo_epi8(u0, u1), ya), hi = _mm256_maddubs_epi16(_mm256_unpackhi_epi8(u0, u1), ya);
        if constexpr (N > 2) {
            const __m256i u2 = codes(c[2] + r / 2, table, low, shift);
            const __m256i u3 = N > 3 ? codes(c[3] + r / 2, table, low, shift) : _mm256_setzero_si256();
            lo = _mm256_add_epi16(lo, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(u2, u3), yb));
            hi = _mm256_add_epi16(hi, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(u2, u3), yb));
        }
        lo = _mm256_sub_epi16(lo, bias), hi = _mm256_sub_epi16(hi, bias);
        add8(acc + r, s + r, _mm256_castsi256_si128(lo));
        add8(acc + r + 8, s + r + 8, _mm256_castsi256_si128(hi));
        add8(acc + r + 16, s + r + 16, _mm256_extracti128_si256(lo, 1));
        add8(acc + r + 24, s + r + 24, _mm256_extracti128_si256(hi, 1));
    }
}

struct Active {
    const uint8_t* at;
    int16_t block;
    int8_t lane, y;
};

// A unit's rows . x into out.
void unit(const uint8_t* cols, int n_in, const block_q8_0* x, float* out) {
    thread_local Active act[4096 + kAhead];
    alignas(32) thread_local float acc[2][8][kUnit], s[kUnit];
    const uint8_t* codes_at = cols + (size_t) n_in / 32 * kUnit;
    int m = 0;
    const auto run = [&] {
        for (int i = 0; i < kAhead; ++i) act[m + i].at = codes_at;
        for (int i = 0, block = -1; i < m;) {
            const Active& a = act[i];
            if (a.block != block) {
                block = a.block;
                scales(cols + (size_t) block * kUnit, _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) x[block].d))), s);
            }
            const uint8_t* c[4];
            int8_t y[4];
            int k = 0;
            for (; i < m && act[i].block == block && act[i].lane == a.lane; ++i, ++k) {
                c[k] = act[i].at, y[k] = act[i].y;
                _mm_prefetch((const char*) act[i + kAhead].at, _MM_HINT_T0);
            }
            float* to = acc[block & 1][a.lane];
            if (k == 1) lane<1>(c, y, s, to);
            else if (k == 2) lane<2>(c, y, s, to);
            else if (k == 3) lane<3>(c, y, s, to);
            else lane<4>(c, y, s, to);
        }
        m = 0;
    };
    std::memset(acc, 0, sizeof acc);
    for (int b = 0; b < n_in / 32; ++b) {
        const __m256i q = _mm256_loadu_si256((const __m256i*) x[b].qs);
        uint32_t live = ~(uint32_t) _mm256_movemask_epi8(_mm256_cmpeq_epi8(q, _mm256_setzero_si256()));
        if (m + 32 > 4096) run();
        for (; live; live &= live - 1) {
            const int i = std::countr_zero(live);
            act[m++] = {codes_at + (size_t) (32 * b + i) * (kUnit / 2), (int16_t) b, (int8_t) (i / 4), x[b].qs[i]};
        }
    }
    run();
    for (int r = 0; r < kUnit; r += 8) {
        __m256 l[8];
        for (int j = 0; j < 8; ++j) l[j] = _mm256_add_ps(_mm256_load_ps(acc[0][j] + r), _mm256_load_ps(acc[1][j] + r));
        for (int j = 0; j < 4; ++j) l[j] = _mm256_add_ps(l[j + 4], l[j]);
        _mm256_storeu_ps(out + r, _mm256_add_ps(_mm256_add_ps(l[0], l[2]), _mm256_add_ps(l[1], l[3])));
    }
}

}  // namespace

bool mxfp4_cols_fits(int n_in, int n_out) noexcept {
    return cpu_avx2_ok() && n_in > 0 && n_in % 64 == 0 && n_out > 0 && n_out % kUnit == 0;
}

size_t mxfp4_cols_bytes(int n_in, int n_out) noexcept { return (size_t) (n_out / kUnit) * unit_bytes(n_in); }

void mxfp4_cols_pack(const uint8_t* rows, size_t row_bytes, int n_in, int n_out, uint8_t* cols) {
    const __m128i low = _mm_set1_epi8(0x0f);
    for (int r = 0; r < n_out; r += 32) {
        uint8_t* scale = cols + (size_t) (r / kUnit) * unit_bytes(n_in) + r % kUnit;
        uint8_t* code = cols + (size_t) (r / kUnit) * unit_bytes(n_in) + (size_t) n_in / 32 * kUnit + r % kUnit / 2;
        for (int g = 0; g < n_in / 32; ++g) {
            const uint8_t* from = rows + (size_t) r * row_bytes + (size_t) g * 17;
            for (int i = 0; i < 32; ++i) scale[(size_t) g * kUnit + i] = from[(size_t) i * row_bytes];
            __m128i t[2][16];   // [rows 0..15, 16..31][column]: a byte a row, columns c (low) and c + 16 (high)
            for (int h = 0; h < 2; ++h) {
                __m128i a[16], b[16];
                for (int i = 0; i < 16; ++i) a[i] = _mm_loadu_si128((const __m128i*) (from + (size_t) (16 * h + i) * row_bytes + 1));
                for (int pass = 0; pass < 4; ++pass) {
                    for (int i = 0; i < 8; ++i) b[2 * i] = _mm_unpacklo_epi8(a[i], a[i + 8]), b[2 * i + 1] = _mm_unpackhi_epi8(a[i], a[i + 8]);
                    std::memcpy(a, b, sizeof a);
                }
                std::memcpy(t[h], a, sizeof a);
            }
            for (int c = 0; c < 16; ++c) {
                const __m128i a = t[0][c], b = t[1][c];
                const __m128i first = _mm_or_si128(_mm_and_si128(a, low), _mm_slli_epi16(_mm_and_si128(b, low), 4));
                const __m128i second = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(a, 4), low), _mm_andnot_si128(low, b));
                _mm_storeu_si128((__m128i*) (code + (size_t) (32 * g + c) * (kUnit / 2)), first);
                _mm_storeu_si128((__m128i*) (code + (size_t) (32 * g + c + 16) * (kUnit / 2)), second);
            }
        }
    }
}

void mxfp4_cols_rows(const uint8_t* cols, int n_in, int n_out, const void* const* act, int nt, float* const* out, int r0, int r1) {
    for (int r = r0; r < r1 && r < n_out; r += kUnit)
        for (int t = 0; t < nt; ++t)
            unit(cols + (size_t) (r / kUnit) * unit_bytes(n_in), n_in, static_cast<const block_q8_0*>(act[t]), out[t] + r);
}

void mxfp4_cols_prefetch(const uint8_t* cols, int n_in, int r0) noexcept {
    const uint8_t* s = cols + (size_t) (r0 / kUnit) * unit_bytes(n_in);
    for (size_t b = 0; b < (size_t) n_in / 32 * kUnit; b += 64) _mm_prefetch((const char*) (s + b), _MM_HINT_T0);
}

}  // namespace qwada::kernels::cpu
