// src/models/qwen4exp/kernels/draft_step_end.cuh - the device side of draft_step_end.hpp: the cumulative draft rule over
// device-memory probabilities and the step end itself, for the kernels that pick a chain step's draft.
#pragma once

#include "qwada/core/draft_cum.hpp"
#include "qwada/models/qwen4exp/kernels/draft_step_end.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace qwada::kernels {

constexpr int kDraftChainSteps = 16;   // chain steps the cumulative rule covers

// The cumulative rule for chain step j: the same products, in the same order, as draft_keep on the host.  hist[0..j)
// are device memory, loaded together before the products.
__device__ __forceinline__ float draft_cum_dev(const float* hist, int j, float p) {
    float h[kDraftChainSteps];
#pragma unroll
    for (int i = 0; i < kDraftChainSteps; ++i) h[i] = i < j ? hist[i] : 0.0f;
    float c = 1.0f;
#pragma unroll
    for (int i = 0; i < kDraftChainSteps; ++i)
        if (i < j) c = c * qwada::core::draft_cum_acc(h[i]);
    return c * qwada::core::draft_cum_acc(p);
}

// One thread: the step end of `se` for the picked token and its probability.
__device__ __forceinline__ void draft_step_end(const DraftStepEnd& se, int32_t tok, float p) {
    *se.tok_dst = tok;
    ((volatile unsigned long long*) se.out)[se.j] =
        (unsigned long long) (uint32_t) tok | ((unsigned long long) __float_as_uint(p) << 32);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    if (se.cond) {
        const bool keep = draft_cum_dev(se.hist, se.j, p) >= __int_as_float(*se.th_bits);
        cudaGraphSetConditional((cudaGraphConditionalHandle) se.cond_h, keep ? 1u : 0u);
    }
#endif
    se.hist[se.j] = p;
}

// Whether `se` can be done: none asked (no tok_dst), or j in range with its pointers, and the conditional built in.
inline bool draft_step_end_ok(const DraftStepEnd& se) {
    if (se.tok_dst == nullptr) return true;
#if !(defined(CUDART_VERSION) && CUDART_VERSION >= 12040)
    if (se.cond) return false;
#endif
    return se.j >= 0 && se.j < kDraftChainSteps && se.out != nullptr && se.hist != nullptr &&
           (!se.cond || se.th_bits != nullptr);
}

}  // namespace qwada::kernels
