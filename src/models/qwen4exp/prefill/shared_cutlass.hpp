#pragma once

#include <cstdint>
#include "qwada/models/qwen4exp/prefill/gemm.hpp"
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

// Keep the scalar gate's library reduction and the router's panel order at each height.
inline bool shared_router_rows(int64_t rows) {
    if (models::qwen4exp::shape_is_flash())
        return rows == 16383 || rows == 24575 || rows == 31999 || rows == 32767;
    return rows == 24575 || rows == 24576 || rows == 31999 || rows == 32000 || rows == 32767 || rows == 32768;
}

bool shared_router(Gemm& gm, const uint16_t* input, const uint16_t* router, const uint16_t* gate,
                   float* logits, float* scalar, int rows);

}  // namespace qwada::prefill::detail
