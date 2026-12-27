#include "common.hpp"
#include "qwada/core/graph.hpp"
#include "qwada/core/load_progress.hpp"
#include "qwada/models/qwen4exp/decode/verify.hpp"
#include "qwada/kernels/pdl.hpp"
#include <algorithm>
#include <cmath>
#include <string>

namespace qwada::core {
using namespace verify_detail;

// Whether the zero-doorbell graph is right for the next window: only while every expert of [lb_, le_) is in VRAM
// now (the host table is the one the device copy was uploaded from).
void Verifier::refresh_ar() {
    if (!all_resident_ || ar_forced_ || hits_.h_res == nullptr || g_ == nullptr) return;
    const int64_t ne = g_->n_expert;
    const int32_t* r = hits_.h_res + lb_ * ne;
    const int64_t n = (le_ < 0 ? g_->n_layers : le_) * ne - lb_ * ne;
    int32_t lo = 0;
    for (int64_t i = 0; i < n; ++i) lo = std::min(lo, r[i]);
    const bool off = lo < 0;
    if (off == ar_off_) return;
    ar_off_ = off;
    qwada::log::info("qwada verify", "layers [%lld, %lld) %s", (long long) lb_,
                 (long long) (le_ < 0 ? g_->n_layers : le_),
                 off ? "have experts out of VRAM: the doorbell graph runs the windows"
                     : "are 100% VRAM resident again: the zero-doorbell graph");
}

void Verifier::keep_resolves(cudaGraphExec_t exec, cudaGraph_t graph) {
    Resolves r;
    size_t n = 0;
    std::vector<cudaGraphNode_t> nodes;
    if (cudaGraphGetNodes(graph, nullptr, &n) == cudaSuccess && n > 0) {
        nodes.resize(n);
        if (cudaGraphGetNodes(graph, nodes.data(), &n) != cudaSuccess) nodes.clear();
    }
    for (cudaGraphNode_t node : nodes) {
        cudaGraphNodeType t;
        cudaKernelNodeParams p{};
        if (cudaGraphNodeGetType(node, &t) == cudaSuccess && t == cudaGraphNodeTypeKernel &&
            cudaGraphKernelNodeGetParams(node, &p) == cudaSuccess && qwada::kernels::kv_stream_resolves((const void*) p.func))
            r.nodes.push_back(node);
    }
    (void) cudaGetLastError();
    if (r.nodes.empty()) {
        cudaGraphDestroy(graph);
        return;
    }
    r.graph = graph;
    resolves_[exec] = std::move(r);
}

bool Verifier::set_resolves(cudaGraphExec_t exec, bool on, std::string& err) {
    const auto it = resolves_.find(exec);
    if (it == resolves_.end() || it->second.on == on) return true;
    for (cudaGraphNode_t node : it->second.nodes)
        if (const cudaError_t e = cudaGraphNodeSetEnabled(exec, node, on ? 1u : 0u); e != cudaSuccess) {
            err = std::string("verify: switching the K/V resolves: ") + cudaGetErrorString(e);
            return false;
        }
    it->second.on = on;
    return true;
}

bool Verifier::capture(int T, std::string& err) {
    cudaGraphExec_t& exec_t = ar_off_ ? exec_nr_[T] : exec_[T];
    if (exec_t != nullptr) return true;
    const bool pdl_try = qwada::kernels::pdl_requested() && !pdl_off_;
    // a window that does not capture or instantiate with programmatic dependent launch is captured again without it
    auto retry_plain = [&](const std::string& why) {
        qwada::log::warn("qwada verify", "the %d-token window failed with programmatic dependent launch (%s): capturing it without", T,
                     why.c_str());
        (void) cudaGetLastError();
        pdl_off_ = true;
        exec_t = nullptr;
        return capture(T, err);
    };
    qwada::kernels::sampler_greedy_reserve(T, (int) n_vocab_, cs_);   // the greedy pick's block lists, made outside the capture
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin capture failed";
        return false;
    }
    std::string rerr;
    pdl_rec_ = pdl_try;
    qwada::kernels::pdl_count() = 0;
    const bool ok = record_window(T, cs_, rerr);
    pdl_rec_ = false;
    const long pdl_n = qwada::kernels::pdl_count();
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        if (pdl_try) return retry_plain(rerr);
        err = rerr;
        return false;
    }
    if (ce != cudaSuccess) {
        if (pdl_try) return retry_plain(cudaGetErrorString(ce));
        err = std::string("verify: end capture: ") + cudaGetErrorString(ce);
        return false;
    }
    prefer_shared_carveout(graph);   // the window's side branches run beside its main chain
    const cudaError_t ie = cudaGraphInstantiateWithFlags(&exec_t, graph, cudaGraphInstantiateFlagUseNodePriority);
    if (ie != cudaSuccess) {
        cudaGraphDestroy(graph);
        if (pdl_try) return retry_plain(cudaGetErrorString(ie));
        err = std::string("verify: instantiate: ") + cudaGetErrorString(ie);
        return false;
    }
    keep_resolves(exec_t, graph);
    const cudaError_t ue = cudaGraphUpload(exec_t, cs_);
    const cudaError_t us = cudaStreamSynchronize(cs_);
    if (pdl_try)
        qwada::log::info("qwada verify", "captured the %d-token window (upload %s, sync %s), %ld programmatic "
                             "dependent launches", T, cudaGetErrorString(ue), cudaGetErrorString(us), pdl_n);
    else
        qwada::log::info("qwada verify", "captured the %d-token window (upload %s, sync %s)", T,
                     cudaGetErrorString(ue), cudaGetErrorString(us));
    return true;
}

}  // namespace qwada::core
