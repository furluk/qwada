// include/qwada/kernels/router.hpp - a sigmoid MoE router: scores from a BF16 gate matrix, the top-k of the biased scores,
// the chosen unbiased scores normalised. A token's result does not depend on the tokens beside it.
#pragma once

#include <cstdint>

namespace qwada::kernels {

struct RouterArgs {
    int n_expert = 512;               ///< a multiple of 32, at most 512
    int n_embd = 0;                   ///< a multiple of 128, at most 8192
    int k = 10;                       ///< at most 16
    float weight_scale = 1.0f;        ///< multiplies the normalised weights
};

/// logits [T][n_expert] = gate . x (fp32; gate row-major [n_expert][n_embd]); s = sigmoid(logit); the top-k of s + bias
/// are chosen (the lower index wins a tie; `bias` may be null), largest first; weights are their s divided by their sum
/// plus 1e-20, times weight_scale. ids and weights are [T][k].
void router_bf16(const float* x, const uint16_t* gate, const float* bias, int n_tokens, const RouterArgs& a, float* logits,
                 int32_t* ids, float* weights, void* stream);

/// The choice router_bf16 makes from its logits.
void router_select(const float* logits, const float* bias, int n_tokens, const RouterArgs& a, int32_t* ids, float* weights,
                   void* stream);

}  // namespace qwada::kernels
