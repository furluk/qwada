// src/models/mistral5/window_blocks.cpp - a window's launches, block by block (adapted from Basalt).
#include "models/mistral5/window.hpp"

#include "qwada/kernels/bf16_gemv.hpp"
#include "qwada/kernels/expert_plan.hpp"
#include "qwada/kernels/mxfp4_experts.hpp"
#include "qwada/kernels/native_mmvq.hpp"
#include "qwada/kernels/router.hpp"
#include "qwada/kernels/row_norm.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace qwada::models::mistral5 {
namespace bk = qwada::kernels;

namespace {
constexpr int kCallRows = 8;   // rows a launch of the shared quantizer and BF16 product takes
}

void Windows::quantize(const float* x, void* xq, int64_t K, int rows) {
    for (int r = 0; r < rows; r += kCallRows)
        bk::native_quantize_q8_1(x + (size_t) r * K, static_cast<uint8_t*>(xq) + (size_t) r * (K / 32) * 36, (int) K,
                                 std::min(kCallRows, rows - r), cur_);
}

// `quantized`: the input's q8_1 codes are in w.xq already.
void Windows::mx8(Work& w, const Mx8& m, const float* x, int rows, float* y, bool quantized) {
    if (!quantized) quantize(x, w.xq, m.K, rows);
    bk::native_mxfp8_mmvq(m.w, w.xq, y, (int) m.K, (int) m.rows, rows, cur_);
}

void Windows::bf16(const Bf16& m, const float* x, int rows, float* y, int64_t ld_y) {
    for (int r = 0; r < rows; r += kCallRows)
        bk::bf16_gemv_fp32_mmvf_multi(x + (size_t) r * m.K, m.K, m.w, y + (size_t) r * ld_y, ld_y, m.K, m.rows,
                                      std::min(kCallRows, rows - r), cur_);
}

// The DeltaProduct of the rows' mixer inputs (w.xa, codes in w.xq) into w.upd. The kept states stay as they are; the rows'
// inputs and the states after them are recorded for settle.
void Windows::gdp(Work& w, const BlockWeights& b, const Shape& sh) {
    const GdpShape& s = g_.gdp;
    const int rows = sh.rows;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK, l = (size_t) b.state;
    const size_t recs = l * (size_t) slots_ * kRows;
    float* conv = rec_conv_ + recs * cc;
    const GdpRecords rec{rt_->at, (int64_t) gconv_floats_, rec_ab_ + recs * abw};
    mx8(w, b.gdp.in, w.xa, rows, w.proj, true);
    bf16(b.gdp.ab, w.xa, rows, w.ab, abw);
    gdp_conv_prep(w.proj, P, b.gdp.conv, gconv_ + l * (s.conv - 1) * cc, rows, s, conv, rec_in_ + recs * cc, w.ab, abw, b.gdp.a_log,
                  b.gdp.dt_bias, cur_, &rec);
    gdp_scan(conv, rec.ab, abw, gs_ + l * sf, gs_win_ + l * sf, (int64_t) gs_floats_, rt_->runs, sh.runs, s, w.go, cur_);
    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s, w.gn, w.xq, cur_);
    mx8(w, b.gdp.out, w.gn, rows, w.upd, true);
}

// The keys, values and indexer keys of the rows' attention inputs `x` into the cache; the indexer's queries and head weights
// into w.qf and w.qw unless `keys_only`.
void Windows::sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                        const RowCells& at, bool keys_only, bool quantized) {
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows, kwr = s.idx_kw.rows;
    mx8(w, s.qkv, x, rows, w.proj, quantized);
    bf16(s.idx_kw, x, rows, w.kw, kwr);
    if (!keys_only) {
        bk::layernorm_rows(x, s.q_norm, s.q_norm_b, rows, g_.n_embd, g_.idx_eps, w.xln, cur_);
        mx8(w, s.idx_q, w.xln, rows, w.iq);
    }
    kv_store(w.proj + qd, w.proj + qd + g_.head_dim, ld, pos, rows, c, cur_, at);
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
    idx_prepare(w.iq, w.kw, kwr, s.k_norm, s.k_norm_b, g_.idx_eps, pos, rows, keys_only ? 0 : g_.idx_heads, head_scale, c, w.qf,
                w.qw, cur_, at);
}

// The sparse attention of the rows' inputs `x` (positions `pos`, keys below `keys`) into `out`.
void Windows::sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                   const RowCells& at, int64_t keys, float* out, bool quantized) {
    sdsa_keys(w, s, c, x, rows, pos, at, false, quantized);
    if (keys > g_.top_k) {
        idx_scores(w.qf, w.qw, pos, rows, g_.idx_heads, g_.top_k, c, keys, w.scores, keys, cur_, at);
        idx_topk(w.scores, keys, pos, rows, g_.top_k, keys, w.sel, w.top_scr, cur_);
    }
    sdsa_attend_q8_1(w.proj, s.qkv.rows, pos, w.sel, rows, g_.n_head, g_.top_k, 1.0f / std::sqrt((float) g_.head_dim), c, keys,
                     w.attn_scr, w.xq, cur_, at);
    mx8(w, s.out, nullptr, rows, out, true);
}

// The router's choices for the rows' inputs `x` (normed), their latent projection, and the pairs without a VRAM copy to the CPU
// (`ring`; the drafter goes without them).
void Windows::moe_route(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring) {
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = g_.n_embd, ra.k = g_.n_used, ra.weight_scale = g_.routed_scale;
    bk::router_bf16(x, mw.router.w, mw.bias, rows, ra, w.rlog, w.ids, w.rw, cur_);
    bf16(mw.lat_down, x, rows, w.lat, g_.n_latent);
    if (ring && m_.experts().off_card(mw.layer)) m_.experts().ring(mw.layer, rows, w.lat, w.ids, cur_);
}

// The chosen experts with a VRAM copy; the host gets the hidden rows of those without their down half (`ring`).
void Windows::moe_own(Work& w, const MoeWeights& mw, int rows, bool ring) {
    Experts& ex = m_.experts();
    const int k = g_.n_used, pairs = rows * k, groups = std::min(pairs, g_.n_expert);
    const bk::Mxfp4ExpertLayout L = bk::mxfp4_expert_layout(g_.n_latent, g_.n_ff_exp, g_.clamp);
    const unsigned long long* down = w.ex_ptr + pairs;
    quantize(w.lat, w.exq, g_.n_latent, rows);
    bk::moe_plan(w.ids, rows, k, g_.n_expert, ex.table(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, cur_, Experts::kParts);
    bk::mxfp4_expert_up(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_tok, groups, pairs, rows, w.exq, w.ex_scr, cur_);
    if (ring && ex.off_card(mw.layer)) ex.hidden(down, w.ex_start, w.ex_ng, w.ex_dst, bk::mxfp4_expert_hidden(L, pairs, w.ex_scr), cur_);
    bk::mxfp4_expert_down(L, down, w.ex_start, w.ex_ng, w.ex_dst, groups, pairs, rows, w.ex_scr, w.ex_rows, cur_);
}

// The CPU's rows beside the card's, their weighted sum's norm and the projection back.
void Windows::moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out) {
    if (m_.experts().off_card(mw.layer)) m_.experts().merge(mw.layer, rows, w.ids, w.ex_rows, ring, cur_);
    latent_combine(w.ex_rows, w.rw, rows, g_.n_used, g_.n_latent, mw.lat_norm, g_.rms_eps, w.latn, {}, cur_);
    bf16(mw.lat_up, w.latn, rows, out, g_.n_embd);
}

void Windows::shared_expert(Work& w, const Mx8& up, const Mx8& down, const float* x, int rows, float* out, bool quantized) {
    mx8(w, up, x, rows, w.ffh, quantized);
    relu2_q8_1(w.ffh, w.ffh, w.xq, (int64_t) rows * up.rows, g_.clamp, cur_);
    mx8(w, down, w.ffh, rows, out, true);
}

// The embedding, the blocks and the head over the staged rows: every row's final normed state into the tap, the head over the
// last `head` rows into the logits. A sublayer's write into the streams waits for the next reads and goes with them. `cut`
// splits the graph where the CPU's part begins.
void Windows::window(const Shape& s, int head, const std::function<void()>& cut) {
    Work& w = w_;
    const int E = g_.n_embd, rows = s.rows;
    const RowCells at{rt_->first, rt_->tiles, s.tiles};
    struct Write {
        const float *u = nullptr, *u2 = nullptr, *write = nullptr, *retain = nullptr;
    } pend;
    const auto step = [&](StreamRead a, StreamRead b, int n) {
        const StreamRead rd[2] = {a, b};
        stream_step(w.streams, pend.u, pend.u2, pend.write, pend.retain, g_.max_forget, rd, n, g_.rms_eps, rows, E, cur_);
        pend = {};
    };
    if (s.embedded) replicate_streams(w.hn, rows, E, w.streams, cur_);
    else embed_streams(m_.embedding(), rt_->tok, rows, E, w.streams, cur_);
    bool whole = true;
    for (const BlockWeights& b : m_.blocks()) {
        if (b.moe.layer >= 0 && std::exchange(whole, false)) cut();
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
            cudaEventRecord(fork_, stream_);
            cudaStreamWaitEvent(side_, fork_, 0);
            cur_ = side_;
            moe_own(w, b.moe, rows, true);
            cur_ = stream_;
            cudaEventRecord(join_, side_);
        } else {
            step(mix, {}, 1);
        }
        if (b.b.kind == Kind::Gdp) gdp(w, b, s);
        else sdsa(w, b.sdsa, caches_[(size_t) b.state], w.xa, rows, rt_->pos, at, s.keys, w.upd, true);
        pend = {w.upd, nullptr, b.attn.write, b.attn.retain};
        if (!moe) continue;
        step({b.ffn.read, b.ffn_norm, w.xf, w.xq}, {}, 1);
        shared_expert(w, b.moe.sh_up, b.moe.sh_down, w.xf, rows, w.upd, true);
        cudaStreamWaitEvent(stream_, join_, 0);
        moe_finish(w, b.moe, rows, true, w.routed);
        pend = {w.upd, w.routed, b.ffn.write, b.ffn.retain};
    }
    step({m_.readout(), m_.output_norm(), w.hn, nullptr}, {}, 1);
    copy_rows(w.hn, nullptr, tap_, rt_->tap, rows, E, cur_);
    if (head > 0) mx8(w, m_.head(), w.hn + (size_t) (rows - head) * E, head, logits_);
}

}  // namespace qwada::models::mistral5
