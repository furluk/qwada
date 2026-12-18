// src/models/qwen4exp/prefill/gdn_chunked.cu - the prompt path's gated delta rule (gdn_recurrence in
// include/qwada/models/qwen4exp/prefill/kernels.hpp), in chunks of 16 tokens on the tensor cores.
// Per chunk and value head, gdn_prepare_kernel builds the L2-normalized BF16 q/k packet, the within-chunk solve
// (I + L)^-1 diag(beta), the decayed q.k products and the cumulative decays; gdn_chunk_kernel then carries the FP32
// state across the chunks: prediction K S and history Q S (TF32 / BF16 MMA), the residual through the solve, the
// output, and S = decay S + K^T diag(suffix) Delta.
// Adapted from Infernix (Ian Ranson and contributors), src/ops/linear_attention/gated_delta_net/chunked/,
// Apache-2.0: see THIRD_PARTY_LICENSES.
#include "qwada/models/qwen4exp/prefill/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "qwada/log.hpp"

#include "qwada/models/qwen4exp/shape.hpp"

namespace qwada::prefill {
using models::qwen4exp::kA3b;
using models::qwen4exp::kA3bShape;
using models::qwen4exp::kFlash;
using models::qwen4exp::kShapeCount;
using models::qwen4exp::shape_index;
static_assert(kShapeCount == 2, "each shape has its own copy of this file's code below and a case in each entry point");

// the code once for each shape: Flash-Next's copy is the code it always had
#define Q4_NS q4_flash
#define Q4_SHAPE kFlash
#include "gdn_chunked_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_a3b
#define Q4_SHAPE kA3b
#include "gdn_chunked_body.inc"
#undef Q4_NS
#undef Q4_SHAPE

// the entry points, to the active shape's copy
uint64_t gdn_work_bytes(int64_t T) {
    if (shape_index() == kA3bShape) return q4_a3b::gdn_work_bytes(T);
    return q4_flash::gdn_work_bytes(T);
}
void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z, const float* gamma, float eps, void* work, float* y, uint16_t* y16, int64_t T, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::gdn_recurrence(state, h, gate, beta, z, gamma, eps, work, y, y16, T, stream);
    return q4_flash::gdn_recurrence(state, h, gate, beta, z, gamma, eps, work, y, y16, T, stream);
}

void gdn_scan(float* state, float* history, float* qkv, const float* conv_w, const float* gate, const float* beta,
              const float* z, const float* gamma, float eps, float* h, float* y, int64_t T, void* stream) {
    const auto& shape = models::qwen4exp::active_shape();
    const int64_t heads = shape.gdn_v, width = shape.value();
    // Keep conv rows and recurrence scratch hot. Split only between complete 16-token state updates.
    constexpr int batch = 1024;
    for (int64_t t = 0; t < T;) {
        const int64_t n = T - t < batch + 256 ? T - t : batch;
        // Start after the completed half rows. Once the convolution consumes its inputs,
        // the first batch's qkv space can hold every batch's recurrence packets.
        float* rows = h + t * width / 2;
        gdn_conv(history, qkv + t * shape.conv(), conv_w, rows, n, stream);
        gdn_recurrence(state, rows, gate + t * heads, beta + t * heads, z + t * width, gamma, eps,
                       qkv, y, reinterpret_cast<uint16_t*>(rows), n, stream);
        t += n;
    }
}

}  // namespace qwada::prefill
