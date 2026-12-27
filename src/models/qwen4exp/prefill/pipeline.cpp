#include "state.hpp"
#include "layout.hpp"
#include "qwada/models/qwen4exp/prefill/prefill.hpp"
#include "qwada/models/qwen4exp/decode/mtp.hpp"
#include "qwada/core/host_plan.hpp"
#include "qwada/core/peer_experts.hpp"
#include <string>

namespace qwada::prefill {
using namespace detail;

float* Prefill::hand_buffer(int b) const { return b == 0 || b == 1 ? impl_->hand[b] : nullptr; }

int64_t Prefill::hand_rows() const { return impl_->hand[0] != nullptr && impl_->hand[1] != nullptr ? impl_->hand_rows : 0; }

bool Prefill::reserve_hand_off(int64_t rows, std::string& err) {
    Impl& m = *impl_;
    if (m.hand[0] != nullptr && m.hand[1] != nullptr && m.hand_rows >= rows) return true;
    for (int b = 0; b < 2; ++b) {
        if (m.hand[b] != nullptr) cudaFreeHost(m.hand[b]);
        m.hand[b] = nullptr;
    }
    m.hand_rows = 0;
    for (int b = 0; b < 2; ++b)
        if (core::host_alloc((void**) &m.hand[b], (size_t) rows * D * 4, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "prefill: the layer split's hand-off buffers";
            return false;
        }
    m.hand_rows = rows;
    return true;
}

bool Prefill::drain_pipeline(std::string& err) {
    bool ok = true;

    if (next_run_.valid()) {
        if (!next_run_.get()) {
            err = next_err_;
            ok = false;
        }
    }

    if (next_ != nullptr) {
        std::string tail_err;
        if (!next_->drain_pipeline(tail_err)) {
            if (ok) err = tail_err;
            ok = false;
        }
    }

    return ok;
}

bool Prefill::kv_landed(bool ok, std::string& err) {
    if (impl_->kv_out == nullptr || cudaStreamSynchronize(impl_->kv_out) == cudaSuccess) return ok;
    if (ok) err = std::string("prefill: the K/V's copy to RAM: ") + cudaGetErrorString(cudaGetLastError());
    return false;
}

bool Prefill::run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err, const RingRelease& release) {
    const bool body_ok = kv_landed(run_impl(tokens, n, pos0, err, release), err);
    // the tokens the warm-up reads belong to this request: wait for it once the run that reads them is over
    impl_->warm.pending = false;
    if (impl_->warm.fut.valid() && (!body_ok || pos0 + n >= impl_->warm.to)) impl_->warm.fut.wait();

    std::string drain_err;
    const bool drain_ok = drain_pipeline(drain_err);

    if (!body_ok) return false;
    if (!drain_ok) {
        err = drain_err;
        return false;
    }
    return true;
}

bool Prefill::run_joint(const std::vector<Part>& parts, std::string& err) {
    std::vector<int64_t> tokens;
    for (const Part& p : parts) {
        if (p.n <= 0 || !core::session_kv_at_home(*p.ss, p.pos0 + p.n) || p.pos0 + p.n > impl_->ss->qsa_states[impl_->ss->qsa_primary()].max_cells) {
            err = "prefill: a part cannot be read jointly";
            return false;
        }
        tokens.insert(tokens.end(), p.tokens, p.tokens + p.n);
    }
    const int64_t n = (int64_t) tokens.size();
    if (n == 0 || n > std::min(chunk(), kJointRows) || next_ || hand_in_ || embd_rows) {
        err = "prefill: a joint read needs one text chunk on one card";
        return false;
    }
    return kv_landed(run_impl(tokens.data(), n, 0, err, {}, &parts), err);
}

}  // namespace qwada::prefill
