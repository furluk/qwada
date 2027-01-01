// src/models/mistral5/kernels/fused_products.hpp - the products that run together with the step behind them: the prompt path's and
// the image encoder's.
//
// Each returns false where the build (one without CUTLASS), the shape or the row count has no such kernel; the caller then takes
// the library's product and the step's own launch.
#pragma once

#include "qwada/models/mistral5/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace qwada::models::mistral5 {

/// y = relu2_bf16(x . w^T): x [rows][k] and w [cols][k] in BF16.
bool relu2_product(const uint16_t* w, int cols, int k, const uint16_t* x, int rows, float cap, uint16_t* y, void* stream);

/// The DeltaProduct's input product over one conversation's rows, then gdp_conv_prep without its `ab` and gdp_conv_commit:
/// w [conv_cols + out_cols][k]. The gates go to gate [rows][out_cols]; `tails` has gdp_tail_floats floats of scratch.
bool gdp_in_product(const uint16_t* w, int k, const uint16_t* x, int rows, const GdpShape& s, const float* conv_w, float* state,
                    float* tails, float* out, float* gate, void* stream);
size_t gdp_tail_floats(int rows, const GdpShape& s);
/// `tails` holds the history at every multiple of these rows: that at row i * kGdpTailRows from float (i - 1) * (conv - 1) * conv_cols on.
constexpr int kGdpTailRows = 128;

/// The encoder's q|k|v product and v_qkv_rope: w [3 * heads * kVisionHead][heads * kVisionHead], x [rows][heads * kVisionHead].
bool v_qkv_product(const uint16_t* w, const uint16_t* x, int rows, int gx, int heads, float theta, uint16_t* q, uint16_t* k, uint16_t* v,
                   void* stream);
/// The encoder's gate|up product and v_swiglu: w [2 * f][n] in v_swiglu's order of columns, x [rows][n], out [rows][f].
bool v_swiglu_product(const uint16_t* w, int f, int n, const uint16_t* x, int rows, uint16_t* out, void* stream);

}  // namespace qwada::models::mistral5
