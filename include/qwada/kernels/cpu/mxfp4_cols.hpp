// include/qwada/kernels/cpu/mxfp4_cols.hpp - an MXFP4 matrix stored by columns, for products whose input is mostly zero: only
// the columns of nonzero inputs are read. The results are the bits of the row kernels (mxfp4_256_rows).
//
// Units of 128 rows lie one after the other. A unit: its rows' E8M0 scales [n_in / 32][128], then each column's codes [n_in][64]:
// byte k of a run of 16 holds rows k and k + 16 (low nibble first) of the run's 32.
#pragma once

#include <cstddef>
#include <cstdint>

namespace qwada::kernels::cpu {

inline constexpr int kMxfp4ColsUnit = 128;

/// Whether the shape fits (n_in a multiple of 64, n_out of a unit) on this CPU.
bool mxfp4_cols_fits(int n_in, int n_out) noexcept;
/// The bytes, as many as the rows'.
size_t mxfp4_cols_bytes(int n_in, int n_out) noexcept;
/// `rows` (block_mxfp4 rows of `row_bytes`) by columns into `cols`.
void mxfp4_cols_pack(const uint8_t* rows, size_t row_bytes, int n_in, int n_out, uint8_t* cols);
/// out[t][r] = row r . act[t] (Q8_0) for r in [r0, r1), whole units. `cols` aligned to 64.
void mxfp4_cols_rows(const uint8_t* cols, int n_in, int n_out, const void* const* act, int nt, float* const* out, int r0, int r1);
/// Fetches the scales of the unit of row r0, which every input reads.
void mxfp4_cols_prefetch(const uint8_t* cols, int n_in, int r0) noexcept;

}  // namespace qwada::kernels::cpu
