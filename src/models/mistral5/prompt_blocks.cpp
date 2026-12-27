// src/models/mistral5/prompt_blocks.cpp - see prompt.hpp: a pass and its blocks.
#include "models/mistral5/bump.hpp"
#include "models/mistral5/prompt.hpp"
#include "qwada/kernels/elementwise.hpp"
#include "qwada/kernels/router.hpp"
#include "qwada/kernels/row_norm.hpp"
#include "qwada/prefill/moe_mxfp4.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qwada::models::mistral5 {
namespace bk = qwada::kernels;
namespace mx = qwada::prefill::mxfp4;

namespace {
constexpr int64_t kKeyStep = 1024;   // the keys' bound of a chunk is a multiple of it
}

void PromptPath::gdp(const BlockWeights& b, const Chunk& c, const PromptState& st) {
    GdpBuf w;
    Bump a{scratch_, 0};
    lay(w, a, R_);
    const GdpShape& s = g_.gdp;
    const int64_t cc = s.conv_cols(), P = b.gdp.in.rows, lab = gdp_prompt_ab_cols(s);
    float* gs = st.gs + (size_t) b.state * s.heads * kGdpV * kGdpK;
    float* hist = st.gconv + (size_t) b.state * (s.conv - 1) * cc;
    split(xa_, (int64_t) c.rows * g_.n_embd, w.hi, w.lo);
    product(b.gdp.in, w.hi, c.rows, w.proj);
    product(b.gdp.ab, w.hi, w.lo, c.rows, w.ab, lab);
    gdp_conv_prep(w.proj, P, b.gdp.conv, hist, c.rows, s, w.conv, nullptr, w.ab, lab, b.gdp.a_log, b.gdp.dt_bias, st_);
    gdp_conv_commit(w.proj, P, 0, hist, 1, c.rows, s, st_);
    gdp_scan_prompt(w.conv, w.ab, lab, gs, gs, c.rows, s, w.go, st_);
    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, c.rows, s, w.gn, nullptr, st_);
    bk::f32_to_bf16_bulk(w.gn, w.hi, (int64_t) c.rows * s.out_cols(), st_);
    product(b.gdp.out, w.hi, c.rows, upd_);
}

void PromptPath::sdsa_keys(const SdsaWeights& s, const SdsaCache& c, const SdsaBuf& w, const float* x, int rows, const int32_t* pos,
                           bool keys_only) {
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, n = (int64_t) rows * g_.n_embd;
    split(x, n, w.hi, w.lo);
    product(s.qkv, w.hi, rows, w.proj);
    product(s.idx_kw, w.hi, w.lo, rows, w.kw, s.idx_kw.rows);
    if (!keys_only) {
        bk::layernorm_rows(x, s.q_norm, s.q_norm_b, rows, g_.n_embd, g_.idx_eps, w.xln, st_);
        bk::f32_to_bf16_bulk(w.xln, w.hi, n, st_);
        product(s.idx_q, w.hi, rows, w.iq);
    }
    kv_store(w.proj + qd, w.proj + qd + g_.head_dim, s.qkv.rows, pos, rows, c, st_);
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
    idx_prepare(w.iq, w.kw, s.idx_kw.rows, s.k_norm, s.k_norm_b, g_.idx_eps, pos, rows, keys_only ? 0 : g_.idx_heads, head_scale, c,
                w.qf, w.qw, st_);
}

void PromptPath::sdsa(const SdsaWeights& s, const SdsaCache& cache, const Chunk& c) {
    SdsaBuf w;
    Bump a{scratch_, 0};
    lay(w, a, R_);
    const int32_t* pos = c.pos + 1;
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows, last = c.pos0 + c.rows;
    const int64_t keys = std::min<int64_t>((last + kKeyStep - 1) / kKeyStep * kKeyStep, m_.context());
    const float scale = 1.0f / std::sqrt((float) g_.head_dim);
    sdsa_keys(s, cache, w, xa_, c.rows, pos, false);
    const int64_t floats = (int64_t) (scratch_ + scratch_bytes_ - reinterpret_cast<uint8_t*>(w.scores)) / 4;
    const bool choose = keys > g_.top_k;
    const int step = choose ? (int) std::min<int64_t>(c.rows, floats / keys) : c.rows;
    for (int r = 0; r < c.rows; r += step) {
        const int n = std::min(step, c.rows - r);
        if (choose) {
            idx_scores(w.qf + (size_t) r * g_.idx_heads * g_.idx_dim, w.qw + (size_t) r * g_.idx_heads, pos + r, n, g_.idx_heads,
                       g_.top_k, cache, keys, w.scores, keys, st_);
            idx_topk(w.scores, keys, pos + r, n, g_.top_k, keys, w.sel, w.top, st_);
        }
        sdsa_attend_rows(w.proj + (size_t) r * ld, ld, pos + r, w.sel, n, g_.n_head, g_.top_k, scale, cache, w.att + (size_t) r * qd, st_);
    }
    bk::f32_to_bf16_bulk(w.att, w.hi, (int64_t) c.rows * qd, st_);
    product(s.out, w.hi, c.rows, upd_);
}

// The routed experts of the inputs xr_ into routed_. The pass's last chunk frees the layer's staging for the layer two after it.
void PromptPath::moe(const MoeWeights& mw, int rows, bool last, bool follows) {
    MoeBuf w;
    Bump a{scratch_, 0};
    lay(w, a, R_);
    const int64_t pairs = (int64_t) rows * g_.n_used;
    split(xr_, (int64_t) rows * g_.n_embd, w.hi, w.lo);
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = g_.n_embd, ra.k = g_.n_used, ra.weight_scale = g_.routed_scale;
    product(mw.router, w.hi, w.lo, rows, w.rlog, g_.n_expert);
    bk::router_select(w.rlog, mw.bias, rows, ra, w.ids, w.rw, st_);
    product(mw.lat_down, w.hi, w.lo, rows, w.lat, g_.n_latent);
    mx::quantize_act(w.lat, rows, g_.n_latent, w.act, st_);
    mx::group(w.ids, pairs, g_.n_used, g_.n_expert, w.group, w.pair, w.tok, st_);
    const int half = mw.layer & 1;
    if (stage_n_ > 0) cudaStreamWaitEvent(st_, copied_[half], 0);
    mx::experts({g_.n_latent, g_.n_ff_exp, g_.clamp}, blobs_ + (size_t) mw.layer * g_.n_expert, g_.n_expert, pairs, w.group, w.pair,
                w.tok, w.act, w.hidden, w.rows, st_);
    if (stage_n_ > 0 && last) {
        cudaEventRecord(done_[half], st_);
        if (mw.layer + 2 < g_.n_moe) issue(mw.layer + 2);
        else if (follows && g_.n_moe % 2 == 0) issue(half), ahead_ = true;   // the next pass's first layers
    }
    latent_combine(w.rows, w.rw, rows, g_.n_used, g_.n_latent, mw.lat_norm, g_.rms_eps, w.latn, st_);
    split(w.latn, (int64_t) rows * g_.n_latent, w.hi, w.lo);
    product(mw.lat_up, w.hi, w.lo, rows, routed_, g_.n_embd);
}

// The MLP of the inputs xr_ into upd_.
void PromptPath::mlp(const Mx8& up, const Mx8& down, int rows) {
    MlpBuf w;
    Bump a{scratch_, 0};
    lay(w, a, R_);
    bk::f32_to_bf16_bulk(xr_, w.x, (int64_t) rows * g_.n_embd, st_);
    product(up, w.x, rows, w.v);
    relu2_bf16(w.v, w.h, (int64_t) rows * up.rows, g_.clamp, st_);
    product(down, w.h, rows, upd_);
}

void PromptPath::block(const BlockWeights& b, Chunk& c, const PromptState& st, bool last, bool follows) {
    const auto step = [&](const Ports* to, const float* u2, std::initializer_list<StreamRead> reads) {
        stream_step(c.streams, to ? upd_ : nullptr, u2, to ? to->write : nullptr, to ? to->retain : nullptr, g_.max_forget, reads.begin(),
                    (int) reads.size(), g_.rms_eps, c.rows, g_.n_embd, st_);
    };
    if (b.b.kind == Kind::Mlp) {
        step(nullptr, nullptr, {{b.ffn.read, b.ffn_norm, xr_, nullptr}});
        mlp(b.up, b.down, c.rows);
        step(&b.ffn, nullptr, {});
        return;
    }
    const StreamRead mix{b.attn.read, b.attn_norm, xa_, nullptr};
    const bool experts = b.moe.layer >= 0;
    if (experts) {
        step(nullptr, nullptr, {{b.moe.read, b.moe.norm, xr_, nullptr}, mix});
        moe(b.moe, c.rows, last, follows);
    } else {
        step(nullptr, nullptr, {mix});
    }
    if (b.b.kind == Kind::Gdp) gdp(b, c, st);
    else sdsa(b.sdsa, st.caches[b.state], c);
    if (!experts) return step(&b.attn, nullptr, {});
    step(&b.attn, nullptr, {{b.ffn.read, b.ffn_norm, xr_, nullptr}});
    mlp(b.moe.sh_up, b.moe.sh_down, c.rows);
    step(&b.ffn, routed_, {});
}

// The chunk's final states, and the MTP block's caches of its rows whose next token is known: every row but the last, and the
// row before the chunk unless its entry is there (`before`).
void PromptPath::finish(Chunk& c, const PromptState& st, bool before) {
    if (!st.mtp) return;
    const int64_t E = g_.n_embd;
    const StreamRead out{m_.readout(), m_.output_norm(), upd_, nullptr};
    stream_step(c.streams, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &out, 1, g_.rms_eps, c.rows, g_.n_embd, st_);
    const int from = before ? 0 : 1, n = c.rows - from;   // row i: token i beside the state before it
    if (before) cudaMemcpyAsync(upd_ - E, st.h_last, (size_t) E * 4, cudaMemcpyDeviceToDevice, st_);
    if (n > 0) {
        const MtpWeights& mt = *m_.mtp();
        SdsaBuf w;
        Bump a{scratch_, 0};
        lay(w, a, R_);
        embed_rows(m_.embedding(), c.tokens + from, n, g_.n_embd, xr_, st_);
        mtp_concat(xr_, upd_ + (from - 1) * E, mt.enorm, mt.hnorm, g_.rms_eps, n, g_.n_embd, w.cat, st_);
        bk::f32_to_bf16_bulk(w.cat, w.hi, (int64_t) n * 2 * E, st_);
        product(mt.eh, w.hi, n, xr_);
        bk::rms_norm_rows(xr_, mt.attn_norm, n, g_.n_embd, g_.rms_eps, xa_, st_);
        sdsa_keys(mt.sdsa, *st.mtp, w, xa_, n, c.pos + from, true);
    }
    cudaMemcpyAsync(st.h_last, upd_ + (c.rows - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, st_);
}

bool PromptPath::pass(const PromptPass& p, const PromptState& st, bool& stopped, std::string& err) {
    stopped = false;
    cudaEventSynchronize(staged_);
    int32_t* h = io_h_;
    for (int s = 0, at = 0; s < p.chunks; ++s) {
        Chunk& c = chunks_[s];
        c.rows = (int) ((int64_t) p.rows * (s + 1) / p.chunks) - at;
        c.pos0 = p.pos + at;
        if (c.rows < 1 || c.rows > R_ || p.chunks > S_) return err = "a prompt pass past its buffers", false;
        std::copy(p.tokens + at, p.tokens + at + c.rows, h);
        for (int i = 0; i <= c.rows; ++i) h[c.rows + i] = (int32_t) (c.pos0 - 1 + i);
        cudaMemcpyAsync(c.tokens, h, (size_t) c.rows * 4, cudaMemcpyHostToDevice, st_);
        cudaMemcpyAsync(c.pos, h + c.rows, (size_t) (c.rows + 1) * 4, cudaMemcpyHostToDevice, st_);
        h += 2 * c.rows + 1;
        at += c.rows;
    }
    cudaEventRecord(staged_, st_);
    const std::vector<BlockWeights>& blocks = m_.blocks();
    const auto fresh = [&] { wide_at_.clear(), wide_used_ = 0; };
    try {
        for (int s = 0; s < p.chunks; ++s)
            embed_streams(m_.embedding(), chunks_[s].tokens, chunks_[s].rows, g_.n_embd, chunks_[s].streams, st_);
        start();
        for (size_t b = 0; b < blocks.size(); ++b) {
            if (b >= 2) {   // two blocks ahead of the card at most
                cudaEventSynchronize(ran_[b & 1]);
                if (p.step && !p.step((double) (b - 1) / (double) blocks.size())) {
                    ahead_ = false;
                    stopped = true;
                    return true;
                }
            }
            fresh();
            for (int s = 0; s < p.chunks; ++s) block(blocks[b], chunks_[s], st, s + 1 == p.chunks, p.follows);
            cudaEventRecord(ran_[b & 1], st_);
        }
        fresh();
        for (int s = 0; s < p.chunks; ++s) finish(chunks_[s], st, s > 0 || p.before);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace qwada::models::mistral5
