#pragma once

#include <cstdint>

namespace qwada::prefill::detail {

// Separate row-major BF16 weights. Down includes SiLU and rounds to BF16, injection stays FP32.
bool hc_cutlass(const uint16_t* input, const uint16_t* down, const uint16_t* inject, uint16_t* lo16, float* inj,
                int rows, void* stream);

}  // namespace qwada::prefill::detail
