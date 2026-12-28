// include/qwada/kernels/cpu/mxfp4_cols.hpp - an MXFP4 matrix stored by columns, for products whose input is mostly zero: only
// the columns of nonzero inputs are read.
//
// Units of 128 rows, each its rows' E8M0 scales [n_in / 32][128], then the columns' codes [n_in][64]: byte k of a run of 16
// holds rows k and k + 16 (low nibble first) of the run's 32.
//
// A product runs in parts, each over a range of the input's blocks of 32 values: a block adds to a row its exact integer sum
// times the two scales, and the parts' sums are added in order. The bits do not depend on who computes which part.
#pragma once

#include <cstddef>
#include <cstdint>

namespace qwada::kernels::cpu {

inline constexpr int kMxfp4ColsParts = 8;

/// Whether the shape fits (n_in a multiple of 256, up to 4096, n_out of 128) on this CPU.
bool mxfp4_cols_fits(int n_in, int n_out) noexcept;
/// The bytes, as many as the rows'.
size_t mxfp4_cols_bytes(int n_in, int n_out) noexcept;
/// `rows` (block_mxfp4 rows of `row_bytes`) by columns into `cols`.
void mxfp4_cols_pack(const uint8_t* rows, size_t row_bytes, int n_in, int n_out, uint8_t* cols);
/// Part `part`'s sums over act (a Q8_0 row) into acc [n_out]. `cols` and `acc` aligned to 64.
void mxfp4_cols_part(const uint8_t* cols, int n_in, int n_out, const void* act, int part, float* acc);
/// out [n_out] = the sums acc [kMxfp4ColsParts][n_out].
void mxfp4_cols_sum(const float* acc, int n_out, float* out);
/// out[t][r] = row r . act[t], all of it.
void mxfp4_cols_rows(const uint8_t* cols, int n_in, int n_out, const void* const* act, int nt, float* const* out);
/// Fetches the scales of a part, which every input reads.
void mxfp4_cols_prefetch(const uint8_t* cols, int n_in, int n_out, int part) noexcept;

}  // namespace qwada::kernels::cpu
