#pragma once

#include <cstdint>
#include "qwada/models/qwen4exp/shape.hpp"

namespace qwada::prefill::detail {

// Full chunks follow the planner's grid. The final token can be left for decode.
inline bool large_cutlass_rows(int64_t rows) {
    return rows > 16384 && rows <= 32768 && (rows % 256 == 0 || rows % 256 == 255);
}

// Shorter full projections can select a different FP32 reduction between aligned row counts.
inline bool flash_cutlass_rows(int64_t rows) {
    return models::qwen4exp::shape_is_flash() && rows >= 8191 && rows <= 16384 &&
           (rows >= 12287 || (rows - 1) % 2048 >= 1920);
}

// QKV projection through convolution and SiLU. Scratch holds three rows per tile and the final history.
bool gdn_cutlass_conv(const uint16_t* input, const uint16_t* weights, float* history, const float* conv_w,
                      float* scratch, float* h, int rows, void* stream);

// Same buffers and recurrence grid as gdn_project_scan. Requires a supported row count for the active shape.
bool gdn_cutlass_scan(const uint16_t* input, const uint16_t* weights, float* state, float* history, float* qkv,
                      const float* conv_w, const float* gate, const float* beta, const float* z, const float* gamma,
                      float eps, float* h, float* y, int64_t rows, void* stream);

}  // namespace qwada::prefill::detail
