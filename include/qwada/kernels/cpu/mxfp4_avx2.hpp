// include/qwada/kernels/cpu/mxfp4_avx2.hpp - MXFP4 rows against Q8_0 activations, several tokens at once, in AVX2 and
// AVX-VNNI: per token bit for bit ggml's single-token AVX2 dot.
#pragma once

#include <cstddef>
#include <cstdint>

namespace qwada::kernels::cpu {

/// Whether rows of n values fit these kernels (a multiple of 64, at most 16384).
bool mxfp4_256_fits(int n) noexcept;

/// out[t][r] = w_r . a[t] for rows [r0, r1) of row_bytes each.
void mxfp4_256_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0,
                    int r1);

/// The two builds (`_base`: AVX2; `_vnni`: AVX-VNNI, behind cpu_avxvnni_ok), for the parity tests.
void mxfp4_256_rows_base(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                         int r0, int r1);
void mxfp4_256_rows_vnni(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                         int r0, int r1);

}  // namespace qwada::kernels::cpu
