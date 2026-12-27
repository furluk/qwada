// src/models/mistral5/session_forward.cpp - a session's forward: a call's staging, the window's graph, the blocks' launches
// and the draw (adapted from Basalt).
#include "models/mistral5/session.hpp"

#include "qwada/kernels/bf16_gemv.hpp"
#include "qwada/kernels/expert_plan.hpp"
#include "qwada/kernels/mxfp4_experts.hpp"
#include "qwada/kernels/native_mmvq.hpp"
#include "qwada/kernels/router.hpp"
#include "qwada/kernels/row_norm.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qwada::models::mistral5 {
namespace bk = qwada::kernels;

namespace {
constexpr int kCallRows = 8;   // rows a launch of the shared quantizer and BF16 product takes
}

// A call's tokens and positions (pos0..) to the card.
void Session::stage(Work& w, const int32_t* tokens, int rows, int64_t pos0) {
    const int slot = (int) (stage_n_++ % kStage);
    cudaEventSynchronize(stage_ev_[slot]);
    int32_t* io = io_h_ + (size_t) slot * 2 * kRows;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens[i];
        io[w.R + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(w.io, io, (size_t) 2 * w.R * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
}

// A window of `rows` rows at pos0, the head over its last `head` rows: its graph by shape. A shape's first window runs direct.
bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err) {
    if (!sh_.prompt->end(err)) return false;
    m_.experts().ready(stream_);
    stage(sh_.w, tokens, rows, pos0);
    const int64_t keys = keys_of(pos0 + rows - 1);
    lookups_ += (int64_t) rows * g_.n_used * g_.n_moe;
    win_pos_ = pos0;
    win_rows_ = rows;
    win_tok_.assign(tokens, tokens + rows);
    const uint64_t key = ((uint64_t) keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows;
    try {
        if (const auto it = graphs_.find(key); it != graphs_.end()) {
            if (!it->second.launch(stream_, err)) return false;
        } else if (direct_.insert(key).second) {
            window(rows, head, keys);
        } else {
            core::CapturedGraph gr;
            if (!gr.begin(stream_, err)) return false;
            window(rows, head, keys);
            if (!gr.end(stream_, err) || !gr.launch(stream_, err)) return false;
            graphs_.emplace(key, std::move(gr));
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return check(err) && !m_.experts().failed(err);
}

void Session::quantize(const float* x, void* xq, int64_t K, int rows) {
    for (int r = 0; r < rows; r += kCallRows)
        bk::native_quantize_q8_1(x + (size_t) r * K, static_cast<uint8_t*>(xq) + (size_t) r * (K / 32) * 36, (int) K,
                                 std::min(kCallRows, rows - r), cur_);
}

// `quantized`: the input's q8_1 codes are in w.xq already.
void Session::mx8(Work& w, const Mx8& m, const float* x, int rows, float* y, bool quantized) {
    if (!quantized) quantize(x, w.xq, m.K, rows);
    bk::native_mxfp8_mmvq(m.w, w.xq, y, (int) m.K, (int) m.rows, rows, cur_);
}

void Session::bf16(const Bf16& m, const float* x, int rows, float* y, int64_t ld_y) {
    for (int r = 0; r < rows; r += kCallRows)
        bk::bf16_gemv_fp32_mmvf_multi(x + (size_t) r * m.K, m.K, m.w, y + (size_t) r * ld_y, ld_y, m.K, m.rows,
                                      std::min(kCallRows, rows - r), cur_);
}

// The DeltaProduct of the rows' mixer inputs (w.xa, codes in w.xq) into w.upd. The kept state stays as it is; the rows'
// inputs and the state after them are recorded for settle.
void Session::gdp(Work& w, const BlockWeights& b, int rows) {
    const GdpShape& s = g_.gdp;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK, l = (size_t) b.state;
    float *in = rec_in_ + l * kRows * cc, *conv = rec_conv_ + l * kRows * cc, *ab = rec_ab_ + l * kRows * abw;
    mx8(w, b.gdp.in, w.xa, rows, w.proj, true);
    bf16(b.gdp.ab, w.xa, rows, ab, abw);
    gdp_conv_prep(w.proj, P, b.gdp.conv, gconv_ + l * (s.conv - 1) * cc, rows, s, conv, in, ab, abw, b.gdp.a_log, b.gdp.dt_bias, cur_);
    gdp_scan(conv, ab, abw, gs_ + l * sf, gs_win_ + l * sf, rows, s, w.go, cur_);
    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s, w.gn, w.xq, cur_);
    mx8(w, b.gdp.out, w.gn, rows, w.upd, true);
}

// The keys, values and indexer keys of the rows' attention inputs `x` into the cache; the indexer's queries and head weights
// into w.qf and w.qw unless `keys_only`.
void Session::sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                        bool keys_only, bool quantized) {
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows, kwr = s.idx_kw.rows;
    mx8(w, s.qkv, x, rows, w.proj, quantized);
    bf16(s.idx_kw, x, rows, w.kw, kwr);
    if (!keys_only) {
        bk::layernorm_rows(x, s.q_norm, s.q_norm_b, rows, g_.n_embd, g_.idx_eps, w.xln, cur_);
        mx8(w, s.idx_q, w.xln, rows, w.iq);
    }
    kv_store(w.proj + qd, w.proj + qd + g_.head_dim, ld, pos, rows, c, cur_);
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
    idx_prepare(w.iq, w.kw, kwr, s.k_norm, s.k_norm_b, g_.idx_eps, pos, rows, keys_only ? 0 : g_.idx_heads, head_scale, c, w.qf,
                w.qw, cur_);
}

// The sparse attention of the rows' inputs `x` (positions `pos`, keys below `keys`) into `out`.
void Session::sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos, int64_t keys,
                   float* out, bool quantized) {
    sdsa_keys(w, s, c, x, rows, pos, false, quantized);
    if (keys > g_.top_k) {
        idx_scores(w.qf, w.qw, pos, rows, g_.idx_heads, g_.top_k, c, keys, w.scores, keys, cur_);
        idx_topk(w.scores, keys, pos, rows, g_.top_k, keys, w.sel, w.top_scr, cur_);
    }
    sdsa_attend_q8_1(w.proj, s.qkv.rows, pos, w.sel, rows, g_.n_head, g_.top_k, 1.0f / std::sqrt((float) g_.head_dim), c, keys,
                     w.attn_scr, w.xq, cur_);
    mx8(w, s.out, nullptr, rows, out, true);
}

// The router's choices for the rows' inputs `x` (normed), their latent projection, and the pairs without a VRAM copy to the CPU
// (`ring`; the drafter goes without them).
void Session::moe_route(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring) {
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = g_.n_embd, ra.k = g_.n_used, ra.weight_scale = g_.routed_scale;
    bk::router_bf16(x, mw.router.w, mw.bias, rows, ra, w.rlog, w.ids, w.rw, cur_);
    bf16(mw.lat_down, x, rows, w.lat, g_.n_latent);
    if (ring && m_.experts().off_card(mw.layer)) m_.experts().ring(mw.layer, rows, w.lat, w.ids, cur_);
}

// The chosen experts with a VRAM copy.
void Session::moe_own(Work& w, const MoeWeights& mw, int rows) {
    const int k = g_.n_used, pairs = rows * k;
    quantize(w.lat, w.exq, g_.n_latent, rows);
    bk::moe_plan(w.ids, rows, k, g_.n_expert, m_.experts().table(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, cur_);
    bk::mxfp4_expert_grouped(bk::mxfp4_expert_layout(g_.n_latent, g_.n_ff_exp, g_.clamp), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst,
                             w.ex_tok, std::min(pairs, g_.n_expert), pairs, rows, w.exq, w.ex_scr, w.ex_rows, cur_);
}

// The CPU's rows beside the card's, their weighted sum's norm and the projection back.
void Session::moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out) {
    if (m_.experts().off_card(mw.layer)) m_.experts().merge(mw.layer, rows, w.ids, w.ex_rows, ring, cur_);
    latent_combine(w.ex_rows, w.rw, rows, g_.n_used, g_.n_latent, mw.lat_norm, g_.rms_eps, w.latn, cur_);
    bf16(mw.lat_up, w.latn, rows, out, g_.n_embd);
}

void Session::shared_expert(Work& w, const Mx8& up, const Mx8& down, const float* x, int rows, float* out, bool quantized) {
    mx8(w, up, x, rows, w.ffh, quantized);
    relu2_q8_1(w.ffh, w.ffh, w.xq, (int64_t) rows * up.rows, g_.clamp, cur_);
    mx8(w, down, w.ffh, rows, out, true);
}

// The embedding, the blocks and the head over the staged rows: every row's final normed state into the tap, the head over the
// last `head` rows into the logits. A sublayer's write into the streams waits for the next reads and goes with them.
void Session::window(int rows, int head, int64_t keys) {
    Work& w = sh_.w;
    const int E = g_.n_embd;
    const int32_t* pos = w.io + w.R;
    struct Write {
        const float *u = nullptr, *u2 = nullptr, *write = nullptr, *retain = nullptr;
    } pend;
    const auto step = [&](StreamRead a, StreamRead b, int n) {
        const StreamRead rd[2] = {a, b};
        stream_step(w.streams, pend.u, pend.u2, pend.write, pend.retain, g_.max_forget, rd, n, g_.rms_eps, rows, E, cur_);
        pend = {};
    };
    embed_streams(m_.embedding(), w.io, rows, E, w.streams, cur_);
    for (const BlockWeights& b : m_.blocks()) {
        if (b.b.kind == Kind::Mlp) {
            step({b.ffn.read, b.ffn_norm, w.xf, w.xq}, {}, 1);
            shared_expert(w, b.up, b.down, w.xf, rows, w.upd, true);
            pend = {w.upd, nullptr, b.ffn.write, b.ffn.retain};
            continue;
        }
        const bool moe = b.moe.layer >= 0;
        const StreamRead mix{b.attn.read, b.attn_norm, w.xa, w.xq};
        if (moe) {
            step({b.moe.read, b.moe.norm, w.xr, nullptr}, mix, 2);
            moe_route(w, b.moe, w.xr, rows, true);
            cudaEventRecord(sh_.fork, stream_);
            cudaStreamWaitEvent(sh_.side, sh_.fork, 0);
            cur_ = sh_.side;
            moe_own(w, b.moe, rows);
            cur_ = stream_;
            cudaEventRecord(sh_.join, sh_.side);
        } else {
            step(mix, {}, 1);
        }
        if (b.b.kind == Kind::Gdp) gdp(w, b, rows);
        else sdsa(w, b.sdsa, caches_[(size_t) b.state], w.xa, rows, pos, keys, w.upd, true);
        pend = {w.upd, nullptr, b.attn.write, b.attn.retain};
        if (!moe) continue;
        step({b.ffn.read, b.ffn_norm, w.xf, w.xq}, {}, 1);
        shared_expert(w, b.moe.sh_up, b.moe.sh_down, w.xf, rows, w.upd, true);
        cudaStreamWaitEvent(stream_, sh_.join, 0);
        moe_finish(w, b.moe, rows, true, w.routed);
        pend = {w.upd, w.routed, b.ffn.write, b.ffn.retain};
    }
    step({m_.readout(), m_.output_norm(), w.hn, nullptr}, {}, 1);
    cudaMemcpyAsync(tap_, w.hn, (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
    if (head > 0) mx8(w, m_.head(), w.hn + (size_t) (rows - head) * E, head, logits_);
}

// The picks of the window's `rows` head rows; the request's rows start at t0.
const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, std::string& err) {
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true, sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = bias_on_ ? bias_ : nullptr;
    const bool greedy = sp.greedy || sp.temperature <= 0.f;
    if (!greedy && bk::sampler_list_len(sp.top_k, g_.n_vocab) > bk::kSamplerNarrowMax && !bk::sampler_wide_reserve(g_.n_vocab, stream_)) {
        err = "out of device memory for the sampler's list";
        return nullptr;
    }
    hist_len_ = r.history != nullptr ? r.history_len : 0;
    if (hist_len_ > hist_cap_) {
        cudaStreamSynchronize(stream_);
        if (hist_) cudaFree(hist_);
        hist_ = nullptr, hist_cap_ = 0;
        if (cudaMalloc((void**) &hist_, (size_t) kRows * hist_len_ * 4) != cudaSuccess) {
            cudaGetLastError();
            err = "out of device memory for the penalties' tokens";
            return nullptr;
        }
        hist_cap_ = hist_len_;
    }
    if (hist_len_ > 0)
        cudaMemcpyAsync(hist_, r.history + (size_t) t0 * hist_len_, (size_t) rows * hist_len_ * 4, cudaMemcpyHostToDevice, stream_);
    sampling_ = sp;
    bk::sample_tokens(logits_, rows, g_.n_vocab, hist_len_ > 0 ? hist_ : nullptr, hist_len_, sp, pick_, stream_);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace qwada::models::mistral5
