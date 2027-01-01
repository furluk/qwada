// include/qwada/kernels/cpu/mxfp4_avx2.hpp - MXFP4 rows against Q8_0 activations, several tokens at once, in AVX2 and
// AVX-VNNI: per token bit for bit ggml's single-token AVX2 dot.
//
// The rows lie in units of 32, as the card's kernels copy them in aligned pieces: first the rows' E8M0 scales
// [n / 128][32][4], then their codes [n / 128][32][4][16], a step of 4 blocks of each row after the other.
#pragma once

#include <cstddef>
#include <cstdint>

namespace qwada::kernels::cpu {

/// Whether rows of n values fit these kernels (a multiple of 128, at most 16384).
bool mxfp4_units_fits(int n) noexcept;
/// n_out rows (a multiple of 32; block_mxfp4, n / 32 * 17 bytes each) as units, as many bytes.
void mxfp4_units_pack(const uint8_t* rows, int n, int n_out, uint8_t* units);

/// out[t][r] = w_r . a[t] for rows [r0, r1).
void mxfp4_units_rows(const uint8_t* units, int n, const void* const* act, int nt, float* const* out, int r0, int r1);

/// The two builds (`_base`: AVX2; `_vnni`: AVX-VNNI, behind cpu_avxvnni_ok), for the parity tests.
void mxfp4_units_rows_base(const uint8_t* units, int n, const void* const* act, int nt, float* const* out, int r0, int r1);
void mxfp4_units_rows_vnni(const uint8_t* units, int n, const void* const* act, int nt, float* const* out, int r0, int r1);

}  // namespace qwada::kernels::cpu
