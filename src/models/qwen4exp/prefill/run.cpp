#include "experts.hpp"
#include "qwada/models/qwen4exp/prefill/prefill.hpp"
#include "qwada/models/qwen4exp/decode/mtp.hpp"
#include "qwada/core/progress.hpp"
#include "qwada/models/qwen4exp/decode/layout.hpp"
#include "qwada/core/peer_experts.hpp"
#include "qwada/core/diag.hpp"
#include "qwada/models/qwen4exp/prefill/kernels.hpp"
#include <algorithm>
#include <string>

namespace qwada::prefill {
using namespace detail;

constexpr int64_t kStopRows = 2048;   // from here a chunk can be stopped between its layers

bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err, const RingRelease& release,
                       const std::vector<Part>* joint) {
    err.clear();
    Run run(*this, tokens, n, pos0, err, release, joint);
    const bool ok = run.execute();
    if (!ok)   // what it had under way ends before the caller goes back to a checkpoint
        for (cudaStream_t st : {run.m.cs, run.m.copy, run.m.kv_out})
            if (st) cudaStreamSynchronize(st);
    return ok;
}

bool Prefill::Run::execute() {
    // The direct successor's future lives on the Prefill object. Intermediate
    // stages therefore do not drain the complete remaining GPU chain here.
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    owner.rows_in_place_ = false;
    cached_experts(m.cache ? m.host_res : nullptr, (size_t) (g.n_layers * g.n_expert), owner.lent_, m.in_cache);
    if (m.hist_on && !rows_in_place) m.hist_tokens += n;   // a kept chunk's tokens counted in the run that kept it
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    for (int64_t c0 = 0; c0 < n; c0 += chunk_len(c0)) {
        if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
        Chunk chunk(*this, c0);
        if (!chunk.execute()) return false;
        const int flow = chunk.finish();
        if (flow < 0) return false;
        if (flow > 0) break;
    }
    return finish();
}

bool Prefill::Run::finish() {
    // Do not drain the successor here. This is the overlap: an intermediate
    // stage can return while later GPUs are still processing the previous chunk.
    if (joint) {
        for (const Part& p : *joint)
            for (int64_t t = std::max<int64_t>(0, p.n - 2); t < p.n; ++t) {
                p.ss->ple_prev[0] = p.ss->ple_prev[1];
                p.ss->ple_prev[1] = (int32_t) p.tokens[t];
            }
    } else {
        ss.ple_prev[0] = prev[0];
        ss.ple_prev[1] = prev[1];
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    static const bool tp_check = qwada::core::exp_flag("qsa_two_pass_check", 0) != 0 &&
                                 qwada::core::exp_flag("qsa_select_3x", 0) == 0;
    if (tp_check) log_two_pass_counts(m.cs);
    owner.stats_.ms_total += ms_since(t_start);
    return true;
}

bool Prefill::Run::Chunk::early_fusion() const {
    // Change dispatch only. The short layout keeps its ring and MMQ scratch, including
    // the space used to size PLE projection batches. Every layer must support fusion.
    using namespace qwada::models::qwen4exp;
    return T >= 2048 && shape_index() == kA3bShape && g.n_expert == kA3b.n_expert && K == kA3b.top_k &&
           core::exp_flag("qwen4_early_fusion", 0) == 1 && LB == 0 && LE == g.n_layers &&
           remote_device < 0 && !m.pp && lay0.native && !mmq_plan().fallback && fused_ring();
}

bool Prefill::Run::Chunk::can_graph_layers() {
    if (!m.resident_only || stream_all || !first_stage || !single_chunk || T != n || T >= 2048 ||
        LB != 0 || LE != g.n_layers || m.pp || remote_device >= 0 || !m.cs ||
        core::exp_flag("qwen4_prefill_graph", 1) != 1 || core::exp_flag("qsa_two_pass_check") != 0) return false;
    // Host grouping waits for the picks. Check every layer before starting a capture.
    int qsa = 0;
    for (int64_t l = 0; l < LE; ++l) {
        if (core::is_qsa_layer(g, l) && !core::qsa_kv_at_home(ss.qsa_states[qsa++], pos0 + n)) return false;
        mmq::Resident table;
        if (!Experts(*this, l).resident_table(table)) return false;
    }
    return true;
}

bool Prefill::Run::Chunk::layers() {
    bool graph = can_graph_layers();
    struct Behind {   // the layers the GPU has yet to finish
        cudaEvent_t at[2] = {};
        int64_t n = 0;
        ~Behind() { for (cudaEvent_t e : at) if (e) cudaEventDestroy(e); }
        cudaError_t step(cudaStream_t s) {   // waits for the end of the step before the last one
            cudaEvent_t& e = at[n++ % 2];
            cudaError_t st = e ? cudaEventSynchronize(e) : cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
            return st == cudaSuccess ? cudaEventRecord(e, s) : st;
        }
    } behind;
    // A long chunk can be stopped between its layers; a short one is over before that pays. Reading the routing back keeps
    // the host in step with the GPU, and without it the host waits so that the GPU is at most two layers behind.
    const bool stops = owner.should_stop && !run.joint && T >= kStopRows && LB == 0 && LE == g.n_layers && remote_device < 0 && !m.pp;
    for (int64_t l = LB; l < LE;) {
        if (stops && l > LB && owner.should_stop()) { err = "cancelled"; return false; }
        if ((owner.between_layers || (stops && m.resident_only)) && l > LB) {
            if (const cudaError_t st = behind.step(cs); st != cudaSuccess) {
                err = std::string("prefill: ") + cudaGetErrorString(st);
                return false;
            }
            if (owner.between_layers && !owner.between_layers((double) (l - LB) / (double) (LE - LB), false, err)) return false;
        }
        // Leave the PLE upload outside capture. Record the next pair while the GPU runs the last.
        if (!graph || l < 2) {
            if (!layer(l++)) return false;
            continue;
        }
        const auto end = std::min<int64_t>(l + 2, LE);
        const auto gdn0 = gdn_index, qsa0 = qsa_index, resident0 = owner.stats_.experts_resident;
        const bool normed0 = normed;
        cudaGraph_t recording = nullptr;
        cudaGraphExec_t exec = nullptr;
        cudaError_t status = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal);
        if (status == cudaSuccess) {
            bool ok = true;
            for (int64_t i = l; ok && i < end; ++i) ok = layer(i);
            status = cudaStreamEndCapture(cs, &recording);
            if (ok && status == cudaSuccess) status = cudaGraphInstantiate(&exec, recording, 0);
            if (recording) cudaGraphDestroy(recording);
            if (!ok) return false;
        }
        if (status == cudaErrorMemoryAllocation) {
            // No work was submitted. Undo the host bookkeeping and issue the remaining layers directly.
            cudaGetLastError();
            gdn_index = gdn0;
            qsa_index = qsa0;
            owner.stats_.experts_resident = resident0;
            normed = normed0;
            graph = false;
            continue;
        }
        if (status == cudaSuccess) status = cudaGraphLaunch(exec, cs);
        if (exec) cudaGraphExecDestroy(exec);
        if (status != cudaSuccess) {
            err = std::string("prefill: layer graph: ") + cudaGetErrorString(status);
            return false;
        }
        l = end;
    }
    return true;
}

int64_t Prefill::Run::Chunk::mark_row() const {
    const Mark& k = owner.mark_;
    if (k.to == nullptr || T < 4 * kMarkRows || k.want <= p0 || k.want > p0 + T || run.joint || LB != 0 || LE != g.n_layers || owner.next_ != nullptr ||
        remote_device >= 0 || m.pp || (ple_on && !ple_batch))
        return 0;
    return std::max<int64_t>(0, std::min(k.want - p0, T - kMarkRows) / kMarkRows * kMarkRows);
}

bool Prefill::Run::Chunk::execute() {
    core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);
    ++owner.stats_.chunks;
    if (!inputs()) return false;
    if (!start_stream()) return false;
    m.ahead_layer = m.guess_layer = -1;
    mark = mark_row();
    owner.marked_ = -1;
    if (!layers()) return false;
    if (mark > 0) owner.marked_ = p0 + mark;
    if (run.draft && run.draft->uses_mtp()) {
        const auto* wn = m.wt->find("output_hc_norm.weight");
        const auto* wd = m.wt->find("output_hc_down.weight");
        const auto* wu = m.wt->find("output_hc_up.weight");
        if (!wn || !wd || !wu) { err = "prefill: an output_hc_* weight is missing"; return false; }
        const auto* norm = (const float*) wn->data;
        gr_norm_rs(m.R, norm, EPS, m.grs, m.xn16, T, m.cs);
        if (!bf16_proj(m.gemm, wd, m.xn16, m.lo, T, "output_hc_down.weight", err)) return false;
        gr_silu(m.lo, m.lo16, T, m.cs);
        up_mix(m.gemm, (const uint16_t*) wu->data, m.lo16, m.gated, m.R, m.grs, norm,
               nullptr, m.mixed_bf, nullptr, T, m.cs);
        if (!run.draft->tap_prefill(m.dmtp_features, LE, m.mixed_bf, (int) T, m.cs, err)) return false;
    }
    if (!run.draft) return true;
    if (!run.joint)
        return T == draft_offset ||
               run.draft->commit_prefill(m.dmtp_features, p0 + draft_offset, (int) (T - draft_offset), m.cs, err);
    for (const Segment& r : segments)
        if (!run.draft->commit_prefill(m.dmtp_features, r.p0, (int) r.n, m.cs, err, r.store, r.at)) return false;
    return true;
}

}  // namespace qwada::prefill
