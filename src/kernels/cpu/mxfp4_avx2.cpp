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

bool mxfp4_256_fits(int n) noexcept { return n > 0 && n % (2 * QK_MXFP4) == 0 && n <= kMaxN; }

void mxfp4_256_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0,
                    int r1) {
    if (nt <= 0 || r0 >= r1) return;
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) mxfp4_256_rows_vnni(w, row_bytes, n, act, nt, out, r0, r1);
    else mxfp4_256_rows_base(w, row_bytes, n, act, nt, out, r0, r1);
}

}  // namespace qwada::kernels::cpu
