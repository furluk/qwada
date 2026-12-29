// include/qwada/models/qwen4exp/kernels/draft_projection.hpp - the drafters' Q4_K projections, BF16 output.
#pragma once

#include <cstdint>

namespace qwada::kernels {

/// native_q4_k_mmvq_bf16 with kernels fitted to the drafters' shapes in exact mode; other shapes take the shared
/// kernels. The same bits either way.
void draft_q4_k_mmvq(const void* weights, const void* x_q8_1, uint16_t* y, int n_in, int n_out, int ncols, void* stream);

/// Exact projections of a prompt's columns, a multiple of eight up to 256 at once. Input width 2048 or 10240, output a
/// multiple of four.
void draft_q4_k_prompt(const void* weights, const void* x_q8_1, uint16_t* y, int n_in, int n_out, int ncols, void* stream);

}  // namespace qwada::kernels
