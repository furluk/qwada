#include "common.hpp"
#include "record.hpp"
#include "expert_plan.hpp"
#include "qwada/models/qwen4exp/decode/verify.hpp"
#include "qwada/models/qwen4exp/decode/native_head.hpp"
#include "qwada/kernels/elementwise.hpp"
#include "qwada/kernels/native_mmvq.hpp"
#include "qwada/models/qwen4exp/kernels/cvec.hpp"
#include "qwada/models/qwen4exp/kernels/hc_fused.hpp"
#include "qwada/models/qwen4exp/kernels/verify_kernels.hpp"
#include <string>

namespace qwada::core {
using namespace verify_detail;

// The decode window's overlap structure (all always on): in windows of 2+ tokens the shared expert's side kernels run
// at the greatest stream priority, so their blocks are scheduled ahead of the routed experts' queued blocks; in windows
// of 1-2 tokens a GDN layer's z projection is forked at that priority beside the qkv projection; the MoE route is
// split (CUDA0's plan and q8_1 rows on the main stream, the ring for the peer card and the CPU pool on a stream of its
// own) with the hc read's router items writing the FFN input's q8_1 rows and the gate/up launch building CUDA0's plan
// itself; the combine runs as the wait kernel's programmatic dependent.  A QSA layer's K, V and the indexer key/query
// run on branches of their own beside the query projection; its block scores skip a window whose selections are all
// the identity; the head's hyper-connection read does every column in one launch; layer 1's PLE takes two launches;
// the attention's merge also writes the output projection's q8_1 rows.  The attention's hc read writes the
// projections' q8_1 rows, and a GDN layer's qkv and z projections are one dense_tc_pair launch.

// ================================ THE WINDOW, AS CAPTURED ================================
//
// The stream is ordered pre(0) | post(0) pre(1) | post(1) pre(2) | ...: each layer's mixer and router, then its
// experts and combine, with the next layer's mixer launched behind them.
bool Verifier::record_window(int T, cudaStream_t cs, std::string& err) {
    WindowRecorder recorder(*this, T, cs, err);
    return recorder.run();
}

void Verifier::WindowRecorder::hc_read(const kernels::HcFusedArgs& h) {
    using namespace qwada::kernels;
    const int n = h.T;
    row_groups(n, [&](int t, int m) {
        HcFusedArgs a = h;
        a.T = m;
        const auto rows = [&](auto*& p, int64_t stride) { if (p != nullptr) p += t * stride; };
        const auto packed = [&](void*& p) { if (p != nullptr) p = (uint8_t*) p + q8_rows(N, t); };
        rows(a.R, HC * N); rows(a.R_out, HC * N); rows(a.xn, HC * N);
        rows(a.bo_prev, N); rows(a.mixed, N);
        rows(a.inj_prev, HC); rows(a.inject_out, HC); rows(a.rs, HC);
        rows(a.lo, g.hc_lr); rows(a.logits, NE); rows(a.ids, K); rows(a.weights, K); rows(a.gate_sh, 1);
        packed(a.xq); packed(a.xq_sh);
        if (t + m < n)
            for (auto& p : a.pf) p = nullptr;   // the next read's weights only after the last group
        hc_fused_read(a, cs);
    });
}

bool Verifier::WindowRecorder::run() {
    using namespace qwada::kernels;
    if (!inputs()) return false;
    fuse_head_gr = (v_.le_ == g.n_layers) && (v_.head_ != nullptr && v_.head_->loaded()) &&
                              !cvec().covers(g.n_layers - 1);
    if (!pre(v_.lb_)) return false;
    for (int64_t l = v_.lb_; l < v_.le_; ++l) {
        if (!post(l)) return false;
        if (l + 1 < v_.le_ && !pre(l + 1)) return false;
    }
    if (lz_open) cudaStreamWaitEvent(cs, v_.lz_join_, 0);
    if (v_.le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
        float* hout = v_.hand_out_ + (size_t) hrow0 * HB;
        copy_from_mapped(hout, v_.R_, (int64_t) T * HC * N, cs);
        copy_from_mapped(hout + (size_t) T * HC * N, v_.bo_, (int64_t) T * N, cs);
        copy_from_mapped(hout + (size_t) T * (HC + 1) * N, v_.inj2_, (int64_t) T * HC, cs);
        if (!v_.batch_rec_ && v_.next_ != nullptr && v_.next_->m_flag_ != nullptr) signal_flag(v_.next_->m_flag_ + 12, 1, cs);
        return true;
    }
    return head();
}

}  // namespace qwada::core
