#include "common.hpp"

namespace qwada::core {

using namespace mtp_detail;

// [round, h1 <- rule(p0)] -> IF h1 [step 1, h2 <- rule(p0, p1)] -> IF h2 [...] ...  Every record
// is copied once, by the round.  The host applies the same rule to the same probabilities, so it waits only for
// the drafts the graph makes; the device side only removes the host round trip between steps.
bool MtpDrafter::prewarm(std::string& err) {
    const OnDevice on_device(device_);
    const int max_steps = std::min(max_t_ - 1, max_drafts_);
    if (cond_off_ || max_steps < 2) return true;
    const int saved = tier_;
    bool ok = true;
    for (int tier = 0; ok && tier < (tier2_.empty() ? 1 : 2); ++tier) {
        tier_ = tier2_.empty() ? saved : tier;
        for (int T = 1; ok && T <= std::min(max_t_, qwada::kernels::kVerifyMaxT) && !cond_off_; ++T)
            ok = capture_cond(T, max_steps);
    }
    tier_ = saved;
    if (!ok && cond_off_) return true;   // the per-step graphs take over, as at a lazy failure
    if (!ok) err = "mtp: draft graph capture";
    return ok;
}

bool MtpDrafter::capture_cond(int T, int steps) {
    cudaGraphExec_t& exec = cond_exec_[tier_][T];
    if (exec && cond_steps_[tier_][T] == steps) return true;
    if (exec) {
        cudaGraphExecDestroy(exec);
        exec = nullptr;
    }
    const bool ok = steps >= 2 && steps <= kMtpChainMax - 1 && capture_chain(exec, steps, [&](int j, std::string& err) {
        const bool rec = j == 0 ? record_round(T, true, err) : record_step(j, false, err);
        if (rec && ctail_ != nullptr && !ctail_done_)
            return qwada::kernels::mtp_draft_cond(*ctail_, probs_, row_ + 1, row_ + 3, cs_, dprob_, j);
        return rec;
    });
    if (!ok) {
        cond_off_ = true;
        return false;
    }
    cond_steps_[tier_][T] = steps;
    return true;
}

// Steps 0 .. steps - 1 as `record` puts them on cs_: step 0, then each later one an IF node on the handle (`ctail_`) that
// the step before it sets.
bool MtpDrafter::capture_chain(cudaGraphExec_t& exec, int steps, const std::function<bool(int, std::string&)>& record) {
    using namespace qwada::kernels;
    std::string err;
    cudaGraph_t top = nullptr;
    cudaGraphConditionalHandle h[kMtpChainMax] = {};
    unsigned long long hv[kMtpChainMax] = {};
    bool ok = cudaGraphCreate(&top, 0) == cudaSuccess;
    for (int j = 1; ok && j < steps; ++j) {
        // reset to 0 at every launch: a skipped step leaves the next one's handle at 0
        ok = cudaGraphConditionalHandleCreate(&h[j], top, 0, cudaGraphCondAssignDefault) == cudaSuccess;
        hv[j] = (unsigned long long) h[j];
    }
    cudaGraphNode_t prev = nullptr;
    if (ok) ok = cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
    if (ok) {
        ctail_ = steps > 1 ? &hv[1] : nullptr;
        ctail_done_ = false;
        const bool rec = record(0, err);
        ctail_ = nullptr;
        cudaGraph_t g0 = nullptr;
        const bool ended = cudaStreamEndCapture(cs_, &g0) == cudaSuccess;
        ok = rec && ended && g0 != nullptr && cudaGraphAddChildGraphNode(&prev, top, nullptr, 0, g0) == cudaSuccess;
        if (g0) cudaGraphDestroy(g0);
    }
    for (int j = 1; ok && j < steps; ++j) {
        cudaGraphNodeParams np{};
        np.type = cudaGraphNodeTypeConditional;
        np.conditional.handle = h[j];
        np.conditional.type = cudaGraphCondTypeIf;
        np.conditional.size = 1;
        cudaGraphNode_t node = nullptr;
        ok = cudaGraphAddNode(&node, top, &prev, nullptr, 1, &np) == cudaSuccess;
        if (!ok) break;
        cudaGraph_t body = np.conditional.phGraph_out[0];
        ok = cudaStreamBeginCaptureToGraph(cs_, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal) ==
             cudaSuccess;
        if (!ok) break;
        ctail_ = j + 1 < steps ? &hv[j + 1] : nullptr;
        ctail_done_ = false;
        const bool rec = record(j, err);
        ctail_ = nullptr;
        cudaGraph_t captured = nullptr;   // the body itself, owned by the node
        ok = cudaStreamEndCapture(cs_, &captured) == cudaSuccess && rec;
        prev = node;
    }
    if (ok) ok = cudaGraphInstantiate(&exec, top, 0) == cudaSuccess;
    if (top) cudaGraphDestroy(top);
    if (ok) {
        cudaGraphUpload(exec, cs_);
        ok = cudaStreamSynchronize(cs_) == cudaSuccess;
    }
    if (!ok) {
        const cudaError_t e = cudaGetLastError();
        qwada::log::warn("qwada mtp", "the conditional draft graph failed (%s%s%s)",
                     cudaGetErrorString(e), err.empty() ? "" : ", ", err.c_str());
        if (exec) cudaGraphExecDestroy(exec);
        exec = nullptr;
    }
    return ok;
}


}
