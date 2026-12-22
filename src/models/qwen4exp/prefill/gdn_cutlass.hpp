#pragma once

#include <cstdint>

namespace qwada::prefill::detail {

// QKV projection through convolution and SiLU. Scratch holds three rows per tile and the final history.
bool gdn_cutlass_conv(const uint16_t* input, const uint16_t* weights, float* history, const float* conv_w,
                      float* scratch, float* h, int rows, void* stream);

// Same buffers and recurrence grid as gdn_project_scan. Only valid for gdn_tile_rows.
bool gdn_cutlass_scan(const uint16_t* input, const uint16_t* weights, float* state, float* history, float* qkv,
                      const float* conv_w, const float* gate, const float* beta, const float* z, const float* gamma,
                      float eps, float* h, float* y, int64_t rows, void* stream);

}  // namespace qwada::prefill::detail
