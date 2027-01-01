// src/kernels/cpu/mxfp4_avx2.cpp - MXFP4 multi-token expert rows in AVX2 (mxfp4_avx2_rows.inc) + AVX-VNNI dispatch.
#include "qwada/kernels/cpu/mxfp4_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "qwada/ggml/ggml_common.h"

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

#include "qwada/kernels/cpu/expert_layout.hpp"

#define QWADA_MXFP4_VNNI 0
#define QWADA_MXFP4_EXPORT(name) name##_base
#include "mxfp4_avx2_rows.inc"

namespace qwada::kernels::cpu {

bool mxfp4_units_fits(int n) noexcept { return n > 0 && n % (kStepBlks * QK_MXFP4) == 0 && n <= kMaxN; }

void mxfp4_units_pack(const uint8_t* rows, int n, int n_out, uint8_t* units) {
    const int steps = n / (kStepBlks * QK_MXFP4);
    const size_t step = (size_t) kUnitRows * kStepBlks, scales = step * steps;
    for (int r0 = 0; r0 < n_out; r0 += kUnitRows, units += scales * 17)
        for (int r = 0; r < kUnitRows; ++r) {
            uint8_t *e = units + (size_t) r * kStepBlks, *q = units + scales + (size_t) r * kStepBlks * 16;
            for (int s = 0; s < steps; ++s, e += step, q += step * 16)
                for (int b = 0; b < kStepBlks; ++b, rows += 17) {
                    e[b] = rows[0];
                    _mm_storeu_si128((__m128i*) (q + 16 * b), _mm_loadu_si128((const __m128i*) (rows + 1)));
                }
        }
}

void mxfp4_units_rows(const uint8_t* units, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) mxfp4_units_rows_vnni(units, n, act, nt, out, r0, r1);
    else mxfp4_units_rows_base(units, n, act, nt, out, r0, r1);
}

}  // namespace qwada::kernels::cpu
