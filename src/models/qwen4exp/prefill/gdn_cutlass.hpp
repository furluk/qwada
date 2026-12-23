#pragma once

#include <cstdint>
#include "qwada/models/qwen4exp/shape.hpp"

namespace qwada::prefill::detail {

inline bool gdn_cutlass_rows(int64_t rows) {
    return rows >= 4095 && rows <= 32768;
}

// Match the full cuBLAS projection's reduction, even when the scan splits it into shorter batches.
inline bool gdn_two_sums(int64_t rows) {
    auto band = [rows](int first, int last, int stride, int width) {
        return rows >= first && rows <= last && (rows - first) % stride < width;
    };
    if (models::qwen4exp::shape_is_flash()) {
        return band(4481, 8704, 2048, 128) || band(4865, 9088, 2048, 128) ||
               band(5313, 11520, 2048, 64) || band(5697, 9856, 2048, 64) ||
               band(10689, 11136, 384, 64) || (rows >= 11859 && rows <= 11904);
    }
    return band(4097, 11392, 512, 128) || (rows >= 11788 && rows <= 11904) ||
           band(12353, 14976, 512, 64);
}

// The full gate product uses a different reduction at some intermediate heights.
inline bool gdn_gate_rows(int64_t rows) {
    const int64_t chunk = rows + (rows & 1);
    return chunk >= (models::qwen4exp::shape_is_flash() ? 8192 : 4096) && chunk <= 32768 &&
           (chunk % 2048 == 0 || chunk == 32000);
}

// QKV projection through convolution and SiLU. Scratch holds three rows per tile and the final history.
bool gdn_cutlass_conv(const uint16_t* input, const uint16_t* weights, float* history, const float* conv_w,
                      float* scratch, float* h, int rows, bool two_sums, void* stream);

// Project the gate and normalize complete heads from the FP32 recurrence output.
bool gdn_cutlass_gate(const uint16_t* input, const uint16_t* weights, const float* y, const float* gamma,
                      float eps, uint16_t* output, int rows, void* stream);

// Supply either precomputed z or the gate weights for a supported row count.
bool gdn_cutlass_scan(const uint16_t* input, const uint16_t* weights, float* state, float* history, float* qkv,
                      const float* conv_w, const float* gate, const float* beta, const float* z,
                      const uint16_t* gate_weights, const float* gamma,
                      float eps, float* h, float* y, int64_t rows, void* stream);

}  // namespace qwada::prefill::detail
