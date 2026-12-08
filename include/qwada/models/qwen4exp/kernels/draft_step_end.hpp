// include/qwada/models/qwen4exp/kernels/draft_step_end.hpp - the end of an MTP draft chain step, as the kernel that picks
// the step's draft does it (mtp_step_end, draft_top1, or the proxy heads' final kernels).
#pragma once

#include <cstdint>

namespace qwada::kernels {

/// The end of chain step j (j < 16) for the picked token and its probability p: tok_dst[0] = token (the next step's
/// input); out[j] = token (low word) with p's float bits (high word) in one 64-bit store, single-copy atomic (out is
/// host-mapped: the host never sees the token without its probability); with `cond`, the conditional (IF) handle
/// cond_h <- the cumulative rule of draft_cum.hpp for step j (hist[0..j) the earlier steps' probabilities, the
/// threshold's float bits at *th_bits); then hist[j] = p.
struct DraftStepEnd {
    int32_t* tok_dst = nullptr;
    uint64_t* out = nullptr;
    float* hist = nullptr;
    const int32_t* th_bits = nullptr;
    unsigned long long cond_h = 0;
    int j = 0;
    int cond = 0;
};

}  // namespace qwada::kernels
