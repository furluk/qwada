// src/models/mistral5/window_draft.cpp - the MTP block: its caches over the conversations' rows (each position's entry reads the
// next token's embedding and the model's final state there) and its chain of drafts after an anchor (adapted from Basalt).
#include "models/mistral5/window.hpp"

#include "qwada/kernels/row_norm.hpp"

#include <algorithm>

namespace qwada::models::mistral5 {
namespace bk = qwada::kernels;

// The MTP caches of the staged positions (at most kRows; launches only): row i reads the embedding of the staged next token and
// the staged row of the tap.
void Windows::mtp_history(int rows) {
    const MtpWeights& mt = *m_.mtp();
    Work& w = w_;
    embed_rows(m_.embedding(), rt_->tok, rows, g_.n_embd, w.xr, cur_);
    mtp_concat(w.xr, tap_, mt.enorm, mt.hnorm, g_.rms_eps, rows, g_.n_embd, w.proj, cur_, rt_->tap);
    mx8(w, mt.eh, w.proj, rows, w.xf);
    bk::rms_norm_rows(w.xf, mt.attn_norm, rows, g_.n_embd, g_.rms_eps, w.xa, cur_);
    sdsa_keys(w, mt.sdsa, caches_.back(), w.xa, rows, rt_->pos, {rt_->first}, true, false);
}

// `n` drafts in a chain for each of `rows` slots (launches only): step j at positions dt_->pos[j] embeds the tokens dt_->tok[j]
// beside the states (the model's at the row before the anchor for the first step, the block's own after), runs the block and
// picks greedily.
void Windows::draft_chain(int n, int rows, int64_t keys) {
    const MtpWeights& mt = *m_.mtp();
    Work& w = dw_;
    const DraftVocab& v = vocab_;
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    const RowCells at{dt_->first, dt_->tiles, rows};
    for (int j = 0; j < n; ++j) {
        embed_rows(m_.embedding(), dt_->tok[j], rows, E, w.xa, cur_);
        mtp_concat(w.xa, j == 0 ? tap_ : w.hn, mt.enorm, mt.hnorm, eps, rows, E, cat_, cur_, j == 0 ? dt_->from : nullptr);
        mx8(w, mt.eh, cat_, rows, x_);
        bk::rms_norm_rows(x_, mt.moe.norm, rows, E, eps, w.xr, cur_);
        cudaEventRecord(fork_, stream_);
        cudaStreamWaitEvent(side_, fork_, 0);
        cur_ = side_;
        moe_route(w, mt.moe, w.xr, rows, false);
        moe_own(w, mt.moe, rows, false);
        cur_ = stream_;
        cudaEventRecord(join_, side_);
        bk::rms_norm_rows(x_, mt.attn_norm, rows, E, eps, w.xa, cur_);
        sdsa(w, mt.sdsa, caches_.back(), w.xa, rows, dt_->pos[j], at, keys, w.upd, false);
        add(x_, w.upd, res_, (int64_t) rows * E, cur_);
        bk::rms_norm_rows(res_, mt.ffn_norm, rows, E, eps, w.xf, cur_);
        shared_expert(w, mt.moe.sh_up, mt.moe.sh_down, w.xf, rows, w.upd, false);
        cudaStreamWaitEvent(stream_, join_, 0);
        moe_finish(w, mt.moe, rows, false, w.routed);
        add(w.routed, w.upd, w.upd, (int64_t) rows * E, cur_);
        add(w.upd, res_, w.upd, (int64_t) rows * E, cur_);
        bk::rms_norm_rows(w.upd, mt.norm, rows, E, eps, w.hn, cur_);
        mx8(w, {m_.head().w, v.base(), E}, w.hn, rows, lo_);
        if (v.more() > 0) mx8(w, {v.rows(), v.more(), E}, nullptr, rows, hi_, true);
        draft_pick(lo_, v.base(), hi_, v.tokens(), v.more(), rows, dt_->tok[j + 1], dt_->prob[j], pick_scr_, cur_);
    }
}

bool Windows::draft_begin(const Lane* lanes, int n_lanes, int n, std::string& err) {
    DraftTable& t = *dt_h_;
    int64_t last = 0;
    for (int i = 0; i < n_lanes; ++i) {
        const Lane& l = lanes[i];
        for (int j = 0; j < kMaxDrafts; ++j) t.pos[j][i] = (int32_t) (l.pos - 1 + j);
        t.tok[0][i] = l.tokens[0];
        t.first[i] = (int32_t) first_cell(l.s->id);
        t.from[i] = l.s->id * (1 + kRows);
        t.tiles[i] = {i, 1};
        last = std::max(last, l.pos + n - 2);
        vocab_.note(l.tokens, 1);
    }
    cudaMemcpyAsync(dt_, dt_h_, sizeof(DraftTable), cudaMemcpyHostToDevice, stream_);
    vocab_.bring(stream_);
    const int64_t keys = keys_of(last);
    const uint64_t key = ((uint64_t) keys << 16) | ((uint64_t) n_lanes << 8) | (uint64_t) n;
    if (!run(drafts_, key, [&](const auto&) { draft_chain(n, n_lanes, keys); }, err)) return false;
    cudaMemcpyAsync(dt_h_, dt_, sizeof(DraftTable), cudaMemcpyDeviceToHost, stream_);
    return check(err);
}

bool Windows::draft_end(std::string& err) {
    if (cudaStreamSynchronize(stream_) == cudaSuccess) return true;
    err = "the drafter failed";
    return false;
}

}  // namespace qwada::models::mistral5
