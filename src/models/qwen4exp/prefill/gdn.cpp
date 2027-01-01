#include "run.hpp"
#include "gdn_projection.hpp"
#ifdef QWADA_GDN_CUTLASS
#include "gdn_cutlass.hpp"
#endif
#include "qwada/kernels/dequant_bf16.hpp"
#include "qwada/models/qwen4exp/prefill/prefill.hpp"
#include "qwada/models/qwen4exp/decode/mtp.hpp"
#include "qwada/models/qwen4exp/decode/layout.hpp"
#include "qwada/models/qwen4exp/prefill/kernels.hpp"

namespace qwada::prefill {
using namespace detail;

bool Prefill::Run::Chunk::gdn(const core::LayerView& v) {
    // ======================= GDN =======================
    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                          *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    const auto state_of = [&](const core::SessionState& s) {
        return s.gdn_state + (size_t) (gdn_index - s.gdn_ord0) * gdn_floats;
    };
    const uint64_t conv_at = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    float* state = state_of(*segments.front().ss);
    float* conv = state + conv_at;
    // Consume the BF16 rows before the wide FP16 projections.
    if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV)) return false;
    if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV)) return false;
    static_assert(kJointRows < 4095);   // joint reads stay below the tiled and fused scans
    bool tile = gdn_tile_rows(T);
#ifdef QWADA_GDN_CUTLASS
    const bool fused = gdn_cutlass_rows(T) &&
        core::exp_flag(models::qwen4exp::shape_is_flash() ? "flash_cutlass" : "qwen4_cutlass", 1) == 1;
    tile |= fused;
#endif
    if (tile && !models::qwen4exp::shape_is_flash()) tile = core::exp_flag("qwen4_gdn_tiles", 1) == 1;
    tile = tile && wqkv->native_data && wqkv->ne0 == N && wqkv->ne1 == C && m.gemm.scratch_elems() >= C * N;
    if (!tile && !native_proj(m.gemm, wqkv, m.mixed_h, m.qkv, T, v.name("attn_qkv.weight"), err)) return false;
    uint16_t* gate_weights = nullptr;
#ifdef QWADA_GDN_CUTLASS
    if (tile && fused && gdn_gate_rows(T) && wg->native_data && wg->ne0 == N && wg->ne1 == ZV && 2 * T >= N) {
        // The gate output buffer can hold its unpacked weights across all scan batches.
        gate_weights = reinterpret_cast<uint16_t*>(m.z);
        qwada::kernels::dequant_f16(wg->native_type, wg->native_data, 0, ZV, N, gate_weights, m.cs);
    }
#endif
    if (!gate_weights && !native_proj(m.gemm, wg, m.mixed_h, m.z, T, v.name("attn_gate.weight"), err)) return false;
    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs);
    if (mark > 0) {
#ifdef QWADA_GDN_CUTLASS
        static_assert(Prefill::kMarkRows == kGdnBatch);
        if (!tile || !fused)
#endif
            mark = -1;
    }
    if (tile) {
        // The entire QKV matrix stays in scratch across batches.
        qwada::kernels::dequant_f16(wqkv->native_type, wqkv->native_data, 0, C, N, m.gemm.scratch(), m.cs);
#ifdef QWADA_GDN_CUTLASS
        if (fused) {
            GdnMark kept;
            if (mark > 0) {
                if (gdn_index == 0 && owner.mark_.before) owner.mark_.before();
                kept = {mark, [&] { keep(state_of(*owner.mark_.to), state, gdn_floats * sizeof(float)); }};
            }
            if (!gdn_cutlass_scan(m.mixed_h, m.gemm.scratch(), state, conv, m.qkv, (const float*) wc->data,
                                  m.gate, m.beta, gate_weights ? nullptr : m.z, gate_weights, (const float*) wnm->data,
                                  EPS, m.hbuf, m.y, T, m.cs, kept)) {
                err = "prefill: fused GDN projection failed";
                return false;
            }
        } else
#endif
        {
            gdn_project_scan(m.gemm, m.mixed_h, m.gemm.scratch(), state, conv, m.qkv, (const float*) wc->data,
                             m.gate, m.beta, m.z, (const float*) wnm->data, EPS, m.hbuf, m.y, T);
        }
    } else if (segments.size() > 1) {
        // Every convolution first: a short segment's recurrence scratch can exceed its own qkv rows.
        for (const Segment& r : segments)
            gdn_conv(state_of(*r.ss) + conv_at, m.qkv + r.at * C, (const float*) wc->data, m.hbuf + r.at * C, r.n, m.cs);
        // A segment's half rows end before the next one's convolution rows begin.
        for (const Segment& r : segments)
            gdn_recurrence(state_of(*r.ss), m.hbuf + r.at * C, m.gate + r.at * HV, m.beta + r.at * HV, m.z + r.at * ZV,
                           (const float*) wnm->data, EPS, m.qkv, m.y, m.y_h + r.at * ZV, r.n, m.cs);
    } else {
        gdn_scan(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data,
                 EPS, m.hbuf, m.y, T, m.cs);
    }
    if (!native_proj(m.gemm, wo, m.y_h, m.bo, T, v.name("ssm_out.weight"), err)) return false;
    ++gdn_index;
    return true;
}

}  // namespace qwada::prefill
