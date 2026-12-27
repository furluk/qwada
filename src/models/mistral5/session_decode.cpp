// src/models/mistral5/session_decode.cpp - decode windows of one session or several, their draws, the calls on a window's
// logits, and the drafts (adapted from Basalt).
#include "models/mistral5/session.hpp"

#include <algorithm>

namespace qwada::models::mistral5 {
namespace bk = qwada::kernels;

// Why the session cannot run the request; empty when it can.
std::string Session::refused(const model::DecodeRequest& r) const {
    if (r.n_tokens < 1) return "an empty window";
    if (st_.stale && r.pos > 0) return "a failed call left the conversation's state unknown: start it over";
    if (r.pos + r.n_tokens > m_.context()) return "the window runs past --max-context";
    return {};
}

model::Result Session::decode_window(const model::DecodeRequest& r) {
    std::string err = refused(r);
    if (!err.empty() || !m_.place_experts(err)) return fail(err);
    st_.stale = true;   // until the window is in
    m_.experts().turn();
    for (int t0 = 0; t0 < r.n_tokens; t0 += kRows) {
        const int n = std::min(kRows, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        const Lane lane{&st_, r.tokens + t0, n, r.pos + t0};
        if (!win_.settle(&lane, 1, err) || !win_.forward(&lane, 1, head, err)) return fail(err);
        head_rows_ = head;
        head_row_ = 0;
        head_serial_ = win_.serial();
        if (t0 == 0) m_.experts().bring_in();
        if (!want) continue;
        const Head h{this, &r, t0, head, 0};
        if (!draw(win_, &h, 1, err)) return fail(err);
        const int32_t* p = win_.picks_host();
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits)
            if (model::Result c = copy_logits(st_.win_rows - 1, r.logits); !c.ok()) return c;
    }
    if (cudaStreamSynchronize(win_.stream()) != cudaSuccess) return fail("the window failed");
    if (m_.experts().failed(err)) return fail(err);
    st_.stale = false;
    return {};
}

model::Result Session::decode_joint(Session* const* s, const model::DecodeRequest* r, int n) {
    const Mistral5Model& m = s[0]->m_;
    Windows& win = s[0]->win_;
    std::vector<Lane> lanes;
    std::vector<Head> heads;
    std::string err;
    int rows = 0;
    for (int i = 0; i < n; ++i) {
        err = s[i]->refused(r[i]);
        if (!err.empty()) return fail(err);
        lanes.push_back({&s[i]->st_, r[i].tokens, r[i].n_tokens, r[i].pos});
        heads.push_back({s[i], &r[i], 0, r[i].n_tokens, rows});
        rows += r[i].n_tokens;
    }
    if (rows > kRows) return fail("a joint window of " + std::to_string(rows) + " rows");
    if (!m.place_experts(err)) return fail(err);
    for (int i = 0; i < n; ++i) s[i]->st_.stale = true;
    m.experts().turn();
    if (!win.settle(lanes.data(), n, err) || !win.forward(lanes.data(), n, rows, err)) return fail(err);
    m.experts().bring_in();
    if (!draw(win, heads.data(), n, err) || m.experts().failed(err)) return fail(err);
    for (const Head& h : heads) {
        h.s->head_rows_ = h.rows;
        h.s->head_row_ = h.row;
        h.s->head_serial_ = win.serial();
        h.s->st_.stale = false;
        const int32_t* p = win.picks_host() + h.row;
        if (h.r->row_tokens) std::copy(p, p + h.rows, h.r->row_tokens);
        if (h.r->next_token) *h.r->next_token = p[h.rows - 1];
    }
    return {};
}

// The head's sampling parameters and penalty tokens.
bool Session::set_draw(const Head& h, std::string& err) {
    const model::DecodeRequest& r = *h.r;
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true, sp.temperature = 0.f;
    sp.counter += (uint64_t) h.t0;
    sp.logit_bias = bias_on_ ? bias_ : nullptr;
    sp.greedy = sp.greedy || sp.temperature <= 0.f;
    sampling_ = sp;
    if (!sp.greedy && bk::sampler_list_len(sp.top_k, g_.n_vocab) > bk::kSamplerNarrowMax &&
        !bk::sampler_wide_reserve(g_.n_vocab, win_.stream())) {
        err = "out of device memory for the sampler's list";
        return false;
    }
    hist_len_ = r.history != nullptr ? r.history_len : 0;
    if (hist_len_ > hist_cap_) {
        cudaStreamSynchronize(win_.stream());
        if (hist_) cudaFree(hist_);
        hist_ = nullptr, hist_cap_ = 0;
        if (cudaMalloc((void**) &hist_, (size_t) kRows * hist_len_ * 4) != cudaSuccess) {
            cudaGetLastError();
            err = "out of device memory for the penalties' tokens";
            return false;
        }
        hist_cap_ = hist_len_;
    }
    if (hist_len_ > 0)
        cudaMemcpyAsync(hist_, r.history + (size_t) h.t0 * hist_len_, (size_t) h.rows * hist_len_ * 4, cudaMemcpyHostToDevice, win_.stream());
    return true;
}

// The heads' picks, each at its logits' row of the window's picks. Neighbours that take the plain best token share a launch.
bool Session::draw(Windows& win, const Head* heads, int n, std::string& err) {
    const int64_t V = heads[0].s->g_.n_vocab;
    int rows = 0;
    for (int i = 0; i < n; ++i) {
        const Head& h = heads[i];
        if (!h.s->set_draw(h, err)) return false;
        rows += h.rows;
    }
    const auto plain = [](const Head& h) { return h.s->sampling_.greedy && !h.s->bias_on_ && h.s->hist_len_ == 0; };
    for (int i = 0; i < n;) {
        const Head& h = heads[i++];
        int take = h.rows;
        if (plain(h))
            for (; i < n && plain(heads[i]); ++i) take += heads[i].rows;
        bk::sample_tokens(win.logits() + (size_t) h.row * V, take, (int) V, h.s->hist_len_ > 0 ? h.s->hist_ : nullptr, h.s->hist_len_,
                          h.s->sampling_, win.picks() + h.row, win.stream());
    }
    if (cudaMemcpyAsync(win.picks_host(), win.picks(), (size_t) rows * 4, cudaMemcpyDeviceToHost, win.stream()) != cudaSuccess ||
        cudaStreamSynchronize(win.stream()) != cudaSuccess) {
        err = "the pick failed";
        return false;
    }
    return true;
}

model::Result Session::set_logit_bias(const float* bias) {
    bias_on_ = bias != nullptr;
    if (bias && cudaMemcpy(bias_, bias, (size_t) g_.n_vocab * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        return fail("writing the token bias failed");
    return {};
}

model::Result Session::resample_row(int row, const float* bias, int32_t& token) {
    if (row < 0 || row >= head_rows_ || head_serial_ != win_.serial()) return fail("the row is not in the last window");
    std::vector<float> host(bias, bias + g_.n_vocab);
    if (bias_on_) {   // the request's own bias stays under the mask
        std::vector<float> own((size_t) g_.n_vocab);
        if (cudaMemcpy(own.data(), bias_, own.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return fail("the redraw failed");
        for (size_t i = 0; i < own.size(); ++i) host[i] += own[i];
    }
    bk::SamplerParams sp = sampling_;
    sp.counter += (uint64_t) row;
    sp.logit_bias = win_.bias_row();
    if (cudaMemcpy(win_.bias_row(), host.data(), host.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) return fail("the redraw failed");
    bk::sample_tokens(win_.logits() + (size_t) (head_row_ + row) * g_.n_vocab, 1, g_.n_vocab,
                      hist_len_ > 0 ? hist_ + (size_t) row * hist_len_ : nullptr, hist_len_, sp, win_.picks(), win_.stream());
    if (cudaMemcpyAsync(win_.picks_host(), win_.picks(), 4, cudaMemcpyDeviceToHost, win_.stream()) != cudaSuccess ||
        cudaStreamSynchronize(win_.stream()) != cudaSuccess)
        return fail("the redraw failed");
    token = win_.picks_host()[0];
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    // the kept ones are the last of the window's rows
    const int from_end = st_.win_rows - 1 - row;
    if (from_end < 0 || from_end >= head_rows_ || head_serial_ != win_.serial()) return fail("the last window kept no logits");
    if (cudaStreamSynchronize(win_.stream()) != cudaSuccess ||
        cudaMemcpy(out, win_.logits() + (size_t) (head_row_ + head_rows_ - 1 - from_end) * g_.n_vocab, (size_t) g_.n_vocab * 4,
                   cudaMemcpyDeviceToHost) != cudaSuccess)
        return fail("copying the logits failed");
    return {};
}

model::Result Session::draft_begin(int32_t anchor, int64_t pos) {
    Session* self = this;
    return draft_joint(&self, &anchor, &pos, 1);
}

// The sessions without room for a draft, or without the state before their anchor, go without.
model::Result Session::draft_joint(Session* const* s, const int32_t* anchors, const int64_t* pos, int n) {
    const Mistral5Model& m = s[0]->m_;
    Windows& win = s[0]->win_;
    for (int i = 0; i < n; ++i) s[i]->pending_ = 0;
    if (!m.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off"};
    std::vector<Lane> lanes;
    std::vector<Session*> own;
    for (int i = 0; i < n; ++i) {
        if (m.context() - pos[i] - 1 < 1 || pos[i] < 1 || s[i]->st_.stale) continue;
        lanes.push_back({&s[i]->st_, anchors + i, 1, pos[i]});
        own.push_back(s[i]);
    }
    std::string err;
    if (lanes.empty()) return {};
    if (lanes.size() > (size_t) kRuns) return fail("the drafter: too many sessions at once");
    if (!win.prompt().end(err) || !win.settle(lanes.data(), (int) lanes.size(), err)) return fail("the drafter: " + err);
    int64_t drafts = m.drafts();
    for (size_t i = lanes.size(); i-- > 0;)
        if (lanes[i].s->mtp_next != lanes[i].pos - 1) {
            lanes.erase(lanes.begin() + (std::ptrdiff_t) i);
            own.erase(own.begin() + (std::ptrdiff_t) i);
        } else {
            drafts = std::min(drafts, m.context() - lanes[i].pos - 1);
        }
    if (lanes.empty()) return {};
    if (!win.draft_begin(lanes.data(), (int) lanes.size(), (int) drafts, err)) return fail("the drafter: " + err);
    for (size_t i = 0; i < own.size(); ++i) own[i]->draft_lane_ = (int) i, own[i]->pending_ = (int) drafts;
    return {};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n) {
    n = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off"};
    if (pending_ == 0) return {};
    std::string err;
    if (!win_.draft_end(err)) return fail(err);
    n = std::min(pending_, max_n);
    for (int j = 0; j < n; ++j) ids[j] = win_.drafted().tok[1 + j][draft_lane_], conf[j] = win_.drafted().prob[j][draft_lane_];
    pending_ = 0;
    return {};
}

}  // namespace qwada::models::mistral5
