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

// The full gate product uses a different reduction at some intermediate heights.
inline bool gdn_gate_rows(int64_t rows) {
    const int64_t chunk = rows + (rows & 1);
    return chunk >= (models::qwen4exp::shape_is_flash() ? 8192 : 4096) && chunk <= 32768 &&
           (chunk % 2048 == 0 || chunk == 32000);
}

// QKV projection through convolution and SiLU. Scratch holds three rows per tile and the final history.
bool gdn_cutlass_conv(const uint16_t* input, const uint16_t* weights, float* history, const float* conv_w,
                      float* scratch, float* h, int rows, void* stream);

// Project the gate and normalize complete heads from the FP32 recurrence output.
bool gdn_cutlass_gate(const uint16_t* input, const uint16_t* weights, const float* y, const float* gamma,
                      float eps, uint16_t* output, int rows, void* stream);

// Supply either precomputed z or the gate weights for a supported row count.
bool gdn_cutlass_scan(const uint16_t* input, const uint16_t* weights, float* state, float* history, float* qkv,
                      const float* conv_w, const float* gate, const float* beta, const float* z,
                      const uint16_t* gate_weights, const float* gamma,
                      float eps, float* h, float* y, int64_t rows, void* stream);

}  // namespace qwada::prefill::detail
