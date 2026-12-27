// src/models/mistral5/session_mtp.cpp - the MTP block: its caches over the conversation's rows (each position's entry reads the
// next token's embedding and the model's final state there) and its chain of drafts after an anchor (adapted from Basalt).
#include "models/mistral5/session.hpp"

#include "qwada/kernels/row_norm.hpp"

#include <algorithm>
#include <stdexcept>

namespace qwada::models::mistral5 {
namespace bk = qwada::kernels;

// The MTP caches of positions pos0 .. pos0 + rows (at most kRows): row i reads the embedding of next[i] and the state h[i].
bool Session::mtp_history(int64_t pos0, int rows, const int32_t* next, const float* h, std::string& err) {
    const MtpWeights& mt = *m_.mtp();
    Work& w = sh_.w;
    stage(w, next, rows, pos0);
    embed_rows(m_.embedding(), w.io, rows, g_.n_embd, w.xr, cur_);
    mtp_concat(w.xr, h, mt.enorm, mt.hnorm, g_.rms_eps, rows, g_.n_embd, w.proj, cur_);
    mx8(w, mt.eh, w.proj, rows, w.xf);
    bk::rms_norm_rows(w.xf, mt.attn_norm, rows, g_.n_embd, g_.rms_eps, w.xa, cur_);
    sdsa_keys(w, mt.sdsa, mtp_cache_, w.xa, rows, w.io + w.R, true, false);
    return check(err);
}

// `n` drafts in a chain (launches only): step j at position dio_[j] embeds token dio_[kMaxDrafts + j] beside the state (the
// model's at the row before the anchor for the first step, the block's own after), runs the block and picks greedily.
void Session::draft_chain(int n, int64_t keys) {
    const MtpWeights& mt = *m_.mtp();
    Work& w = sh_.dw;
    const DraftVocab& v = sh_.vocab;
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    for (int j = 0; j < n; ++j) {
        embed_rows(m_.embedding(), dio_ + kMaxDrafts + j, 1, E, w.xa, cur_);
        mtp_concat(w.xa, j == 0 ? sh_.hin : w.hn, mt.enorm, mt.hnorm, eps, 1, E, sh_.cat, cur_);
        mx8(w, mt.eh, sh_.cat, 1, sh_.x);
        bk::rms_norm_rows(sh_.x, mt.moe.norm, 1, E, eps, w.xr, cur_);
        cudaEventRecord(sh_.fork, stream_);
        cudaStreamWaitEvent(sh_.side, sh_.fork, 0);
        cur_ = sh_.side;
        moe_route(w, mt.moe, w.xr, 1, false);
        moe_own(w, mt.moe, 1);
        cur_ = stream_;
        cudaEventRecord(sh_.join, sh_.side);
        bk::rms_norm_rows(sh_.x, mt.attn_norm, 1, E, eps, w.xa, cur_);
        sdsa(w, mt.sdsa, mtp_cache_, w.xa, 1, dio_ + j, keys, w.upd, false);
        add(sh_.x, w.upd, sh_.res, E, cur_);
        bk::rms_norm_rows(sh_.res, mt.ffn_norm, 1, E, eps, w.xf, cur_);
        shared_expert(w, mt.moe.sh_up, mt.moe.sh_down, w.xf, 1, w.upd, false);
        cudaStreamWaitEvent(stream_, sh_.join, 0);
        moe_finish(w, mt.moe, 1, false, w.routed);
        add(w.routed, w.upd, w.upd, E, cur_);
        add(w.upd, sh_.res, w.upd, E, cur_);
        bk::rms_norm_rows(w.upd, mt.norm, 1, E, eps, w.hn, cur_);
        mx8(w, {m_.head().w, v.base(), E}, w.hn, 1, sh_.logits);
        if (v.more() > 0) mx8(w, {v.rows(), v.more(), E}, nullptr, 1, sh_.logits + v.base(), true);
        draft_pick(sh_.logits, v.base() + v.more(), v.base(), v.tokens(), dio_ + kMaxDrafts + 1 + j, dprob_ + j, sh_.pick_scr, cur_);
    }
}

model::Result Session::draft_begin(int32_t anchor, int64_t pos) {
    pending_ = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off"};
    const int n = (int) std::min<int64_t>(m_.drafts(), m_.context() - pos - 1);
    if (n < 1 || pos < 1 || stale_) return {};
    std::string err;
    if (!sh_.prompt->end(err) || !settle(pos, err)) return fail("the drafter: " + err);
    if (mtp_next_ != pos - 1) return {};   // no state for the row before the anchor
    for (int j = 0; j < kMaxDrafts; ++j) dio_h_[j] = (int32_t) (pos - 1 + j);
    dio_h_[kMaxDrafts] = anchor;
    cudaMemcpyAsync(dio_, dio_h_, (size_t) (kMaxDrafts + 1) * 4, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(sh_.hin, h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
    const int64_t keys = keys_of(pos + n - 2);
    const uint64_t key = ((uint64_t) keys << 8) | (uint64_t) n;
    try {
        sh_.vocab.note(&anchor, 1);
        sh_.vocab.bring(stream_);
        if (const auto it = draft_graphs_.find(key); it != draft_graphs_.end()) {
            if (!it->second.launch(stream_, err)) return fail("the drafter: " + err);
        } else if (draft_direct_.insert(key).second) {
            draft_chain(n, keys);
        } else {
            core::CapturedGraph gr;
            if (!gr.begin(stream_, err)) return fail("the drafter: " + err);
            draft_chain(n, keys);
            if (!gr.end(stream_, err) || !gr.launch(stream_, err)) return fail("the drafter: " + err);
            draft_graphs_.emplace(key, std::move(gr));
        }
    } catch (const std::exception& e) {
        return fail(std::string("the drafter: ") + e.what());
    }
    cudaMemcpyAsync(dio_h_ + kMaxDrafts + 1, dio_ + kMaxDrafts + 1, (size_t) n * 4, cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(dprob_h_, dprob_, (size_t) n * 4, cudaMemcpyDeviceToHost, stream_);
    pending_ = n;
    if (!check(err)) return fail("the drafter: " + err);
    return {};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n) {
    n = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off"};
    if (pending_ == 0) return {};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return fail("the drafter failed");
    n = std::min(pending_, max_n);
    std::copy(dio_h_ + kMaxDrafts + 1, dio_h_ + kMaxDrafts + 1 + n, ids);
    std::copy(dprob_h_, dprob_h_ + n, conf);
    pending_ = 0;
    return {};
}

}  // namespace qwada::models::mistral5
