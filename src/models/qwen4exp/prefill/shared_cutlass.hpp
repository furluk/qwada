#pragma once

#include <cstdint>
#include "qwada/models/qwen4exp/shape.hpp"

namespace qwada::prefill::detail {

// The library's reduction order varies with the row count. A chunk may leave its last token for decode.
inline bool shared_cutlass_rows(int64_t rows) {
    if (rows < 8191 || rows > 32768) return false;
    const int64_t chunk = rows + (rows & 1);
    return chunk == 16384 || chunk == 24576 || chunk == 32000 || chunk == 32768 ||
           chunk == (models::qwen4exp::shape_is_flash() ? 8192 : 12288);
}

// Consecutive gate and up matrices, both row-major and unpacked to FP16.
bool shared_cutlass(const uint16_t* input, const uint16_t* weights, uint16_t* output, int rows, void* stream);

}  // namespace qwada::prefill::detail
