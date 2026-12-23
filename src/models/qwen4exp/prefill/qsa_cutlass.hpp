#pragma once

#include "gdn_cutlass.hpp"
#include "qwada/models/qwen4exp/kernels/rope_scaling.hpp"

#include <cstdint>

namespace qwada::prefill::detail {

inline bool qsa_q_cutlass_rows(int64_t rows) {
    return rows >= 4095 && rows <= 32768;
}

inline bool qsa_q_two_sums(int64_t rows) {
    // Qwen4's Q and GDN QKV projections have the same dimensions.
    if (!models::qwen4exp::shape_is_flash()) return gdn_two_sums(rows);
    if (rows < 4417 || rows > 9984) return false;
    const int offset = (rows - 1) % 1024;
    return (offset >= 320 && offset < 384) ||
           (offset >= (rows <= 6912 ? 640 : 704) && offset < 768);
}

// FP16 input and weights. Only the gate half of each qf head is written.
// The angles array borrows 64 floats per token until the projection completes.
bool qsa_q_cutlass(const uint16_t* input, const uint16_t* weights, const float* norm, float* qf, float* q,
                   float* angles, int rows, int64_t pos0, float eps, const qwada::kernels::RopeScaling& scaling,
                   void* stream);

}  // namespace qwada::prefill::detail
