// src/models/mistral5/session_decode.cpp - decode windows, prompt reads and the calls on a window's logits (adapted from
// Basalt).
#include "models/mistral5/session.hpp"

#include <algorithm>

namespace qwada::models::mistral5 {
namespace bk = qwada::kernels;

namespace {
constexpr int kReportRows = 512;   // prompt rows between two progress reports
}

model::Result Session::decode_window(const model::DecodeRequest& r) {
    std::string err;
    if (r.n_tokens < 1) return fail("an empty window");
    if (stale_ && r.pos > 0) return fail("a failed call left the conversation's state unknown: start it over");
    if (r.pos + r.n_tokens > m_.context()) return fail("the window runs past --max-context");
    if (!m_.place_experts(err)) return fail(err);
    stale_ = true;   // until the window is in
    for (int t0 = 0; t0 < r.n_tokens; t0 += kRows) {
        const int n = std::min(kRows, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        if (!settle(r.pos + t0, err) || !forward(r.tokens + t0, n, r.pos + t0, head, err)) return fail(err);
        head_rows_ = head;
        if (!want) continue;
        const int32_t* p = draw(r, t0, r.row_tokens ? n : 1, err);
        if (!p) return fail(err);
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits)
            if (model::Result c = copy_logits(r.logits); !c.ok()) return c;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return fail("the window failed");
    if (m_.experts().failed(err)) return fail(err);
    stale_ = false;
    return {};
}

model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    std::string err;
    if (stale_ && r.pos > 0) return fail("a failed call left the conversation's state unknown: start it over");
    if (r.pos + r.n_tokens > m_.context()) return fail("the prompt runs past --max-context");
    if (!m_.place_experts(err)) return fail(err);
    stale_ = true;
    head_rows_ = 0;
    int reported = 0;
    for (int t0 = 0; t0 < r.n_tokens; t0 += kRows) {
        if (r.stop && r.stop()) return {};   // the conversation stays stale: nothing continues from here
        const int n = std::min(kRows, r.n_tokens - t0);
        if (!settle(r.pos + t0, err) || !forward(r.tokens + t0, n, r.pos + t0, 0, err)) return fail(err);
        if (r.live) r.live(t0);
        if (r.progress && t0 + n - reported >= kReportRows) r.progress(reported = t0 + n);
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return fail("the prompt failed");
    if (m_.experts().failed(err)) return fail(err);
    stale_ = false;
    return {};
}

model::Result Session::set_logit_bias(const float* bias) {
    bias_on_ = bias != nullptr;
    if (bias && cudaMemcpy(bias_, bias, (size_t) g_.n_vocab * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        return fail("writing the token bias failed");
    return {};
}

model::Result Session::resample_row(int row, const float* bias, int32_t& token) {
    if (row < 0 || row >= head_rows_) return fail("the row is not in the last window");
    std::vector<float> host(bias, bias + g_.n_vocab);
    if (bias_on_) {   // the request's own bias stays under the mask
        std::vector<float> own((size_t) g_.n_vocab);
        if (cudaMemcpy(own.data(), bias_, own.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return fail("the redraw failed");
        for (size_t i = 0; i < own.size(); ++i) host[i] += own[i];
    }
    bk::SamplerParams sp = sampling_;
    sp.counter += (uint64_t) row;
    sp.logit_bias = bias_row_;
    if (cudaMemcpy(bias_row_, host.data(), host.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) return fail("the redraw failed");
    bk::sample_tokens(logits_ + (size_t) row * g_.n_vocab, 1, g_.n_vocab, hist_len_ > 0 ? hist_ + (size_t) row * hist_len_ : nullptr,
                      hist_len_, sp, pick_, stream_);
    if (cudaMemcpyAsync(pick_h_, pick_, 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess)
        return fail("the redraw failed");
    token = pick_h_[0];
    return {};
}

model::Result Session::copy_logits(float* out) {
    if (head_rows_ < 1) return fail("the last window kept no logits");
    if (cudaStreamSynchronize(stream_) != cudaSuccess ||
        cudaMemcpy(out, logits_ + (size_t) (head_rows_ - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return fail("copying the logits failed");
    return {};
}

}  // namespace qwada::models::mistral5
