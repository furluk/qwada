#include "experts.hpp"
#ifdef QWADA_HC_CUTLASS
#include "hc_cutlass.hpp"
#endif
#include "qwada/models/qwen4exp/prefill/prefill.hpp"
#include "qwada/models/qwen4exp/decode/mtp.hpp"
#include "qwada/core/progress.hpp"
#include "qwada/models/qwen4exp/decode/layout.hpp"
#include "qwada/models/qwen4exp/kernels/cvec.hpp"
#include "qwada/models/qwen4exp/prefill/kernels.hpp"
#include "qwada/models/qwen4exp/shape.hpp"
#include <algorithm>
#include <string>

namespace qwada::prefill {
using namespace detail;

bool Prefill::Run::Chunk::layer(int64_t l) {
    core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
    if (owner.on_layer && !run.joint && LB == 0 && owner.next_ == nullptr) owner.on_layer(l, g.n_layers, T, p0);
    core::progress_at("reading the prompt (batched): layer", l, p0);   // a stall names layer and chunk
    const core::LayerView v(*m.wt, l);
    if (l == std::max<int64_t>(LB, 1) && !ple_land()) return false;   // the PLE rows, read from layer 1 on
    if (l == 1 && LB == 0 && ple_on) copy_ahead(1);
    // ---- the PLE block at layer 1, token by token (its conv reads the previous tokens' rows)
    if (!ple_layer(l)) return false;
    Experts experts(*this, l);
    for (int half = 0; half < 2; ++half) {
        // ---- the hyper-connection read of this half
        const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
        const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                          su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
        const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                              *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
        if (!wn || !wd || !wu || !wi) return false;
        const auto* norm = (const float*) wn->data;
        // The expert rows still occupy the storage of lo until the last combine reads them.
        float* lo = pending_write && half == 0 ? m.bo : m.lo;
        int64_t written = 0;
        auto input_rows = [&](int64_t i, int64_t count) {
            if (!pending_write) return m.xn16 + i * D;
            if (half == 1) {
                gr_write_norm_rs(m.R + i * D, m.bo + i * N, m.inj + i * HC, HC, norm, EPS,
                                 m.grs + i * HC, m.xn16, count, m.cs);
            } else {
                moe_combine_norm(m.Dm, m.slot_dev + i * K, m.w + i * K, m.shared + i * N, m.sg + i,
                                 m.R + i * D, m.inj + i * HC, norm, EPS, m.grs + i * HC, m.xn16, count, m.cs);
            }
            written = i + count;
            return m.xn16;
        };
        if (!normed && !pending_write) gr_norm_rs(m.R, norm, EPS, m.grs, m.xn16, T, m.cs);
        bool activated = false;
#ifdef QWADA_HC_CUTLASS
        // Tiled normalization can still have live expert rows in the activation buffer.
        if (!tile_hc && T >= (models::qwen4exp::shape_is_flash() ? 4096 : 14337) && T <= 32768 &&
            core::exp_flag("hc_cutlass", 1) == 1 &&
            wd->kind == core::WeightKind::Bf16InF32 && wd->data && wd->ne0 == D && wd->ne1 == LR &&
            wi->kind == core::WeightKind::Bf16InF32 && wi->data && wi->ne0 == D && wi->ne1 == HC) {
            // Only one matrix can occupy the unpack scratch.
            kernels::Hc8View view;
            if (!kernels::hc8_view(wi->data, view) || !view.owned) {
                if (const auto* down = m.gemm.bf16_rows((const uint16_t*) wd->data, LR, D)) {
                    if (!hc_cutlass(m.xn16, down, (const uint16_t*) wi->data, m.lo16, m.inj, (int) T, m.cs)) {
                        err = "prefill: hyper-connection CUTLASS launch failed";
                        return false;
                    }
                    activated = true;
                }
            }
        }
#endif
        if (!activated && (!tile_hc || !m.hc_pair.run(m.gemm, T, input_rows, *wd, *wi, lo, m.inj))) {
            // Never replay a residual update. Rebuild the normalized rows if a tile reused their buffer.
            if (pending_write) {
                const bool partial = written != 0;
                if (written < T) input_rows(written, T - written);
                if (partial) gr_norm_rs(m.R, norm, EPS, m.grs, m.xn16, T, m.cs);
            }
            if (!bf16_proj(m.gemm, wd, m.xn16, lo, T, sd, err)) return false;
            if (!bf16_proj(m.gemm, wi, m.xn16, m.inj, T, si, err)) return false;
        }
        pending_write = normed = false;
        if (!activated) gr_silu(lo, m.lo16, T, m.cs);
        if (wu->kind != core::WeightKind::Bf16InF32 || !wu->data || wu->ne1 != D || wu->ne0 != LR) {
            err = "prefill: " + su + " is not a resident BF16 tensor of the hc shape";
            return false;
        }
        // the attention half reads only the BF16 and FP16 images of the mixed rows
        experts.packed_input = up_mix(m.gemm, (const uint16_t*) wu->data, m.lo16, m.gated, m.R, m.grs,
                                      (const float*) wn->data, half == 0 ? nullptr : m.mixed, m.mixed_bf,
                                      m.mixed_h, T, m.cs, half != 0 && experts.fused_nat);
        if (half == 0 && run.draft &&
            !run.draft->tap_prefill(m.dmtp_features, l, m.mixed_bf + draft_offset * N, (int) (T - draft_offset), m.cs, err,
                                    m.R + draft_offset * D)) return false;

        if (half == 0 && !core::is_qsa_layer(g, l)) {
            if (!gdn(v)) return false;
        } else if (half == 0) {
            if (!qsa(v)) return false;
        } else {
            if (!moe(experts, v)) return false;
        }
        // ---- the hyper-connection write of this half; fused with the next half's norm when nothing else
        // touches R in between (not the stage's last half, not before the PLE block of layer 1, not under a
        // control vector)
        const int64_t nl = half == 0 ? l : l + 1;
        const bool fuse = nl < LE && !(half == 1 && nl == 1 && ple_on) &&
                          !(half == 1 && qwada::kernels::cvec().covers(l));
        if (tile_hc && fuse && (half == 0 || K == models::qwen4exp::active_shape().top_k)) {
            pending_write = true;
            continue;
        }
        const core::WeightRef* wnn = nullptr;
        if (fuse) {
            const core::LayerView vn(*m.wt, nl);
            wnn = need(vn, half == 0 ? "hc_ffn_norm.weight" : "hc_attn_norm.weight", err);
            if (!wnn) return false;
        }
        if (half == 1 && wnn && K == models::qwen4exp::active_shape().top_k) {
            moe_combine_norm(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.R, m.inj, (const float*) wnn->data, EPS, m.grs,
                             m.xn16, T, m.cs);
            normed = true;
            continue;
        }
        if (half == 1) moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, K, m.cs);
        if (wnn) {
            gr_write_norm_rs(m.R, m.bo, m.inj, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, m.cs);
            normed = true;
        } else {
            gr_write(m.R, m.bo, m.inj, HC, T, m.cs);
        }
        if (half == 1 && qwada::kernels::cvec().covers(l))   // --control-vector-scaled
            qwada::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
    }
    return true;
}

}  // namespace qwada::prefill
