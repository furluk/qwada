#pragma once

#include "qwada/models/qwen4exp/prefill/gemm.hpp"
#include "qwada/models/qwen4exp/prefill/kernels.hpp"
#include "qwada/models/qwen4exp/shape.hpp"

namespace qwada::prefill::detail {

// Keep the full product and its tail in the row ranges with matching FP32 accumulation.
inline bool gdn_tile_rows(int64_t T) {
    return models::qwen4exp::shape_index() == models::qwen4exp::kA3bShape &&
           T >= 4095 && T <= 16384 && (T - 1) % 256 >= 192;
}

// Project each batch immediately before the convolution consumes it. The scan reuses qkv
// as scratch and leaves its FP16 output at the start of the convolution buffer.
inline void gdn_project_scan(Gemm& gm, const uint16_t* input, const uint16_t* weights, float* state, float* history,
                             float* qkv, const float* conv_w, const float* gate, const float* beta, const float* z,
                             const float* gamma, float eps, float* h, float* y, int64_t T) {
    constexpr auto shape = models::qwen4exp::kA3b;
    constexpr int64_t batch = 768;
    static_assert(batch % 16 == 0);
    for (int64_t t = 0; t < T;) {
        // Fold a short tail into the last product to avoid a different reduction on small matrices.
        const int64_t n = T - t < 2 * batch ? T - t : batch;
        gm.f16(input + t * shape.embd, weights, qkv, n, shape.conv(), shape.embd);
        gdn_scan(state, history, qkv, conv_w, gate + t * shape.gdn_v, beta + t * shape.gdn_v,
                 z + t * shape.value(), gamma, eps, h + t * shape.value() / 2, y, n, gm.stream());
        t += n;
    }
}

}  // namespace qwada::prefill::detail
