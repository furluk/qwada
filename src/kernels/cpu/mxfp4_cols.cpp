// src/kernels/cpu/mxfp4_cols.cpp - see mxfp4_cols.hpp. A block of 32 inputs adds to each row its exact integer sum times the two
// scales, block after block; only the columns of nonzero inputs are read.
#include "qwada/kernels/cpu/mxfp4_cols.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "qwada/ggml/ggml_common.h"

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cstring>

#include "qwada/kernels/cpu/expert_layout.hpp"

namespace qwada::kernels::cpu {
namespace {

constexpr int kAhead = 4;        // sums fetched ahead
constexpr int kMostSummed = 20;  // columns whose sum surely fits 16 bits
constexpr int kPass = 8;         // columns a pass adds up
constexpr int kMostRows = 4096;
constexpr int kUnit = 128;

alignas(32) constexpr uint8_t kCodes[32] = {   // twice the E2M1 values, plus 12
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};

float half_scale(uint32_t e) { return std::bit_cast<float>(e < 2 ? 0x00200000u << e : (e - 1u) << 23); }

inline __m256i codes(const uint8_t* p, __m256i table, __m256i low, __m256i shift) {
    const __m256i b = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) p));
    return _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srlv_epi32(b, shift), low));
}

size_t unit_bytes(int n_in) { return (size_t) n_in / 32 * kUnit + (size_t) n_in * (kUnit / 2); }

// sum[r] = (First: 0) + the 2 P columns' codes (plus 12) at `c` . y over a unit; rows 8 .. 15 and 16 .. 23 of each 32 change places
template <int P, bool First>
void pass(const uint8_t* const* c, const int8_t* y, int16_t* sum) {
    const __m256i table = _mm256_load_si256((const __m256i*) kCodes), low = _mm256_set1_epi8(0x0f);
    const __m256i shift = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    __m256i yy[P];
    for (int i = 0; i < P; ++i) yy[i] = _mm256_set1_epi16((int16_t) ((uint8_t) y[2 * i] | (uint8_t) y[2 * i + 1] << 8));
    for (int r = 0; r < kUnit; r += 32) {
        __m256i lo = First ? _mm256_setzero_si256() : _mm256_load_si256((const __m256i*) (sum + r));
        __m256i hi = First ? _mm256_setzero_si256() : _mm256_load_si256((const __m256i*) (sum + r + 16));
        for (int i = 0; i < P; ++i) {
            const __m256i a = codes(c[2 * i] + r / 2, table, low, shift), b = codes(c[2 * i + 1] + r / 2, table, low, shift);
            lo = _mm256_add_epi16(lo, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(a, b), yy[i]));
            hi = _mm256_add_epi16(hi, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(a, b), yy[i]));
        }
        _mm256_store_si256((__m256i*) (sum + r), lo);
        _mm256_store_si256((__m256i*) (sum + r + 16), hi);
    }
}

using Pass = void (*)(const uint8_t* const*, const int8_t*, int16_t*);
constexpr Pass kPasses[2][kPass / 2] = {{pass<1, false>, pass<2, false>, pass<3, false>, pass<4, false>},
                                        {pass<1, true>, pass<2, true>, pass<3, true>, pass<4, true>}};

// acc[r] += (sum[r] - bias) d times half the row's scale 2^(e[r] - 127)
void add(const int16_t* sum, int bias, const uint8_t* e, float d, float* acc) {
    const __m256 dv = _mm256_set1_ps(d);
    const __m256i one = _mm256_set1_epi32(1), two = _mm256_set1_epi32(2);
    const __m128i off = _mm_set1_epi16((int16_t) bias);
    for (int r = 0; r < kUnit; r += 8) {
        const int at = (r & 24) == 8 ? r + 8 : (r & 24) == 16 ? r - 8 : r;
        const __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (e + r)));
        __m256 h = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(v, one), 23));
        if (_mm256_movemask_epi8(_mm256_cmpgt_epi32(two, v)) != 0) {
            alignas(32) float t[8];
            for (int i = 0; i < 8; ++i) t[i] = half_scale(e[r + i]);
            h = _mm256_load_ps(t);
        }
        const __m256 q = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_sub_epi16(_mm_load_si128((const __m128i*) (sum + at)), off)));
        _mm256_store_ps(acc + r, _mm256_fmadd_ps(_mm256_mul_ps(dv, h), q, _mm256_load_ps(acc + r)));
    }
}

uint32_t live(const block_q8_0& x) {
    return ~(uint32_t) _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*) x.qs), _mm256_setzero_si256()));
}

}  // namespace

bool mxfp4_cols_fits(int n_in, int n_out) noexcept {
    return cpu_avx2_ok() && n_in > 0 && n_in % (32 * kMxfp4ColsParts) == 0 && n_out > 0 && n_in <= 4096 && n_out % kUnit == 0 && n_out <= kMostRows;
}

size_t mxfp4_cols_bytes(int n_in, int n_out) noexcept { return (size_t) n_in / 32 * n_out + (size_t) n_in * (n_out / 2); }

void mxfp4_cols_pack(const uint8_t* rows, size_t row_bytes, int n_in, int n_out, uint8_t* cols) {
    const __m128i low = _mm_set1_epi8(0x0f);
    constexpr size_t col = kUnit / 2;
    // A run's 32 bytes [m][g] of a nibble, a = the first 32 rows' (m = 0, 1), as [g][m].
    const auto by_group = [](__m128i a, __m128i b, uint8_t* first, uint8_t* second) {
        const __m128i p = _mm_unpacklo_epi8(a, _mm_srli_si128(a, 8)), q = _mm_unpacklo_epi8(b, _mm_srli_si128(b, 8));
        _mm_storeu_si128((__m128i*) first, _mm_unpacklo_epi16(p, q));
        _mm_storeu_si128((__m128i*) second, _mm_unpackhi_epi16(p, q));
    };
    for (int r = 0; r < n_out; r += 64) {
        uint8_t* scale = cols + (size_t) (r / kUnit) * unit_bytes(n_in) + r % kUnit;
        uint8_t* code = scale - r % kUnit + (size_t) n_in / 32 * kUnit + r % kUnit / 2;
        for (int g = 0; g < n_in / 32; ++g) {
            __m128i t[4][16], e[4];   // [16 rows][column]: a byte a row, columns c (low) and c + 16 (high)
            for (int h = 0; h < 4; ++h) {
                const uint8_t* from = rows + (size_t) (r + 16 * h) * row_bytes + (size_t) g * 17;
                alignas(16) uint8_t s[16];
                __m128i a[16], b[16];
                for (int i = 0; i < 16; ++i) {
                    s[i] = from[(size_t) i * row_bytes];
                    a[i] = _mm_loadu_si128((const __m128i*) (from + (size_t) i * row_bytes + 1));
                }
                for (int pass = 0; pass < 4; ++pass) {
                    for (int i = 0; i < 8; ++i) b[2 * i] = _mm_unpacklo_epi8(a[i], a[i + 8]), b[2 * i + 1] = _mm_unpackhi_epi8(a[i], a[i + 8]);
                    std::memcpy(a, b, sizeof a);
                }
                std::memcpy(t[h], a, sizeof a);
                e[h] = _mm_load_si128((const __m128i*) s);
            }
            uint8_t* to = scale + (size_t) g * kUnit;
            for (int n = 0; n < 2; ++n) by_group(e[n], e[2 + n], to + 16 * n, to + 32 + 16 * n);
            for (int c = 0; c < 16; ++c) {
                __m128i first[2], second[2];
                for (int m = 0; m < 2; ++m) {
                    const __m128i a = t[2 * m][c], b = t[2 * m + 1][c];
                    first[m] = _mm_or_si128(_mm_and_si128(a, low), _mm_slli_epi16(_mm_and_si128(b, low), 4));
                    second[m] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(a, 4), low), _mm_andnot_si128(low, b));
                }
                uint8_t* at = code + (size_t) (32 * g + c) * col;
                by_group(first[0], first[1], at, at + 16);
                by_group(second[0], second[1], at + 16 * col, at + 16 * col + 16);
            }
        }
    }
}

void mxfp4_cols_part(const uint8_t* cols, int n_in, int n_out, const void* act, int part, float* acc) {
    static_assert(kMostSummed % 2 == 0);   // an odd count has room for the column that evens it
    struct Sum {   // up to kMostSummed columns of a block
        int block, n, bias;
        float d;
        const uint8_t* c[kMostSummed];
        int8_t y[kMostSummed];
    };
    constexpr int kMostBlocks = 4096 / 32 / kMxfp4ColsParts;
    const block_q8_0* x = static_cast<const block_q8_0*>(act);
    const int blocks = n_in / 32 / kMxfp4ColsParts, units = n_out / kUnit;
    const size_t unit = unit_bytes(n_in);
    const uint8_t* const codes_at = cols + (size_t) n_in / 32 * kUnit;
    Sum sums[2 * kMostBlocks];
    int m = 0;
    for (int b = part * blocks; b < (part + 1) * blocks; ++b)
        for (uint32_t on = live(x[b]); on;) {
            Sum& s = sums[m++];
            s.block = b, s.n = s.bias = 0;
            s.d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) x[b].d)));
            for (; on && s.n < kMostSummed; on &= on - 1, ++s.n) {
                const int i = std::countr_zero(on);
                s.c[s.n] = codes_at + (size_t) (32 * b + i) * (kUnit / 2), s.y[s.n] = x[b].qs[i];
                s.bias += 12 * s.y[s.n];
            }
            if (s.n % 2 && s.n < kMostSummed) s.c[s.n] = s.c[s.n - 1], s.y[s.n] = 0, ++s.n;
        }
    std::memset(acc, 0, (size_t) n_out * sizeof(float));
    const auto fetch = [&](int i) {   // of the part's m units sums in order
        const Sum& s = sums[i % m];
        const size_t at = (size_t) (i / m) * unit;
        for (int k = 0; k < kUnit; k += 64) _mm_prefetch((const char*) (cols + at + (size_t) s.block * kUnit + k), _MM_HINT_T0);
        for (int k = 0; k < s.n; ++k) _mm_prefetch((const char*) (s.c[k] + at), _MM_HINT_T0);
    };
    alignas(32) int16_t sum[kUnit];
    const int all = m * units;
    for (int i = 0; i < std::min(kAhead, all); ++i) fetch(i);
    for (int u = 0, i = 0; u < units; ++u)
        for (int j = 0; j < m; ++j, ++i) {
            if (i + kAhead < all) fetch(i + kAhead);
            const Sum& s = sums[j];
            const uint8_t* c[kMostSummed];
            for (int k = 0; k < s.n; ++k) c[k] = s.c[k] + (size_t) u * unit;
            for (int k = 0; k < s.n; k += kPass) kPasses[k == 0][std::min(s.n - k, kPass) / 2 - 1](c + k, s.y + k, sum);
            add(sum, s.bias, cols + (size_t) u * unit + (size_t) s.block * kUnit, s.d, acc + (size_t) u * kUnit);
        }
}

void mxfp4_cols_sum(const float* acc, int n_out, float* out) {
    for (int r = 0; r < n_out; r += 64)
        for (int n = 0; n < 2; ++n) {   // the rows 16 n .. + 15 of each 32
            __m256 v[4];                // [g % 4]: the four m of g < 4, then of g >= 4
            for (int g = 0; g < 4; ++g) {
                const float* at = acc + r + 16 * n + 4 * g;
                const auto load = [](const float* p) {
                    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(p)), _mm_load_ps(p + 32), 1);
                };
                v[g] = load(at);
                for (int p = 1; p < kMxfp4ColsParts; ++p) v[g] = _mm256_add_ps(v[g], load(at + (size_t) p * n_out));
            }
            const __m256 a = _mm256_unpacklo_ps(v[0], v[1]), b = _mm256_unpackhi_ps(v[0], v[1]);
            const __m256 c = _mm256_unpacklo_ps(v[2], v[3]), d = _mm256_unpackhi_ps(v[2], v[3]);
            float* to = out + r + 16 * n;
            _mm256_storeu_ps(to, _mm256_shuffle_ps(a, c, 0x44));
            _mm256_storeu_ps(to + 8, _mm256_shuffle_ps(a, c, 0xee));
            _mm256_storeu_ps(to + 32, _mm256_shuffle_ps(b, d, 0x44));
            _mm256_storeu_ps(to + 40, _mm256_shuffle_ps(b, d, 0xee));
        }
}

void mxfp4_cols_rows(const uint8_t* cols, int n_in, int n_out, const void* const* act, int nt, float* const* out) {
    alignas(64) thread_local float acc[(size_t) kMxfp4ColsParts * kMostRows];
    for (int t = 0; t < nt; ++t) {
        for (int p = 0; p < kMxfp4ColsParts; ++p) mxfp4_cols_part(cols, n_in, n_out, act[t], p, acc + (size_t) p * n_out);
        mxfp4_cols_sum(acc, n_out, out[t]);
    }
}

void mxfp4_cols_prefetch(const uint8_t* cols, int n_in, int n_out, int part) noexcept {
    const size_t bytes = (size_t) n_in / 32 / kMxfp4ColsParts * kUnit;
    for (int u = 0; u < n_out / kUnit; ++u)
        for (size_t b = 0; b < bytes; b += 64)
            _mm_prefetch((const char*) (cols + (size_t) u * unit_bytes(n_in) + (size_t) part * bytes + b), _MM_HINT_T0);
}

}  // namespace qwada::kernels::cpu
