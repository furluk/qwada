#include "state.hpp"
#include "layout.hpp"
#include "qwada/ggml/ggml.h"
#include "qwada/models/qwen4exp/prefill/prefill.hpp"
#include "qwada/models/qwen4exp/decode/mtp.hpp"
#include "qwada/models/qwen4exp/decode/dflash2.hpp"
#include "qwada/models/qwen4exp/decode/layout.hpp"
#include "qwada/models/qwen4exp/kernels/ngram.hpp"
#include "qwada/kernels/cpu/expert_layout.hpp"
#include "qwada/models/qwen4exp/geometry.hpp"
#include "qwada/kernels/cpu/pool.hpp"
#include "qwada/models/qwen4exp/kernels/qsa.hpp"
#include "qwada/models/qwen4exp/kernels/kv_stream.hpp"
#include "qwada/models/qwen4exp/kernels/kv_q4.hpp"
#include "qwada/models/qwen4exp/decode/layer.hpp"
#include "qwada/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "qwada/models/qwen4exp/prefill/gemm.hpp"
#include "qwada/models/qwen4exp/prefill/moe_fused.hpp"
#include "qwada/models/qwen4exp/prefill/moe_fused_iq.hpp"
#include "qwada/prefill/moe_mmq.hpp"
#include "qwada/core/peer_experts.hpp"
#include "qwada/models/qwen4exp/prefill/kernels.hpp"
#include "qwada/log.hpp"
#include "qwada/core/diag.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <memory>

namespace qwada::prefill {
using namespace detail;

namespace detail {
int64_t g_stream_all_min = 6144;
int g_ring_depth = kPrefillRingDeep;
double g_pinned_share = 1.0;
// Whether the fused experts' buffers apply: a streamed chunk of a pack the fused kernels cover.
bool fused_ring() {
    const qwada::kernels::cpu::ExpertLayout& lay = qwada::kernels::cpu::expert_layout();
    if (!lay.native) return fused::enabled();
    // EVERY layer: fused_layout() shrinks the MoE buffers to the fused path's needs, so a layer the native kernels do
    // not cover would run MMQ in them at the full chunk and overflow them.  A pack with such a layer keeps MMQ's
    // buffers; its covered layers still take the fused kernels.
    static const bool all = [&lay] {
        for (const auto& f : lay.fmt)
            if (!fused::native_supported(f.gu_type, f.d_type, f.up_type)) return false;
        return !lay.fmt.empty();
    }();
    return all;
}

size_t ple_buffer_bytes(size_t T, const core::SessionState& ss) {
    const auto& ple = ss.ple;
    if (!ple.ready() || (!ple.w.key_bf16 && !ple.w.key_native_data)) return T * N * sizeof(float);
    return ple_buffer_bytes(T, ple.table->packed_bytes(1));
}

int64_t stage_pages(const core::SessionState& ss) {
    const core::QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    if (q0.kv_mode != 1) return 0;
    return q0.home != nullptr && q0.home->staged >= 0 ? std::min(q0.home->staged, q0.n_pages) : q0.n_pages;
}

// the staging pool of a streamed session: the pages of one layer (same sequence in init and bytes_needed)
void take_stage(Alloc& o, const core::SessionState& ss, const qwada::kernels::QsaShapes& s,
                qwada::kernels::KvHostPools& st, bool& ok) {
    const core::QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    const int64_t pages = stage_pages(ss);
    st = {};
    if (pages <= 0) return;
    const size_t rows = (size_t) pages * s.n_head_kv * s.page_size;
    if (q0.kv_q4) {
        st.k_q4 = o.take<uint8_t>(rows * qwada::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
        st.v_q4 = o.take<uint8_t>(rows * qwada::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_int8) {
        st.k_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.v_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
    } else {
        st.k_pool = o.take<uint16_t>(rows * s.head_dim, ok);
        st.v_pool = o.take<uint16_t>(rows * s.head_dim, ok);
    }
}
qwada::kernels::QsaAttnPools pools_of(const qwada::kernels::KvHostPools& h, const int32_t* table) {
    qwada::kernels::QsaAttnPools p;
    p.k_pool = h.k_pool; p.v_pool = h.v_pool; p.k_q = h.k_q; p.v_q = h.v_q; p.k_scale = h.k_scale; p.v_scale = h.v_scale;
    p.k_q4 = h.k_q4; p.v_q4 = h.v_q4;
    p.page_table = table;
    return p;
}

// THE ATTENTION HALF AND THE MoE HALF SHARE THEIR BUFFERS.  A layer runs its attention (GDN or QSA), writes it back
// into the residual, and only then its MoE, so the three sets of scratch are never live at once: one region the size
// of the largest holds them all.  That is a large part of what a prompt token costs, which is what lets a chunk
// grow (every expert is streamed once per chunk, so a bigger chunk streams fewer bytes per token).  The sizes are
// counted with the same `take` sequence `init` uses; a mismatch makes `init` fail with "do not fit", never overlap.
// the conv input, which the recurrence reuses as its scratch
uint64_t gdn_qkv_bytes(size_t T) { return std::max<uint64_t>((uint64_t) T * C * 4, gdn_work_bytes((int64_t) T)); }
uint64_t gdn_set_bytes(size_t T) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<uint8_t>(gdn_qkv_bytes(T), ok); a.take<float>(T * ZV, ok); a.take<float>(T * 2 * HV, ok); a.take<float>(T * HV, ok);
    a.take<float>(T * HV, ok); a.take<float>(T * C, ok); a.take<float>(T * ZV, ok);
    return a.used;
}
// the hyper-connection's rows kept between halves: the mix weights, the bottleneck, the normed residual and its scales
uint64_t hc_set_bytes(size_t T) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * D, ok); a.take<float>(T * LR, ok); a.take<uint16_t>(T * LR, ok);
    a.take<uint16_t>(T * D, ok); a.take<float>(T * HC, ok);
    return a.used;
}
QsaRows qsa_rows(Alloc a, size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch,
                 const qwada::kernels::QsaShapes& s, bool compact, bool& ok) {
    QsaRows r{};
    // Selection writes the IDs and borrows the attention output for two-pass scoring.
    r.ids = a.take<int32_t>(T * cap, ok);
    r.attn = a.take<float>(T * ZV, ok);
    Alloc select = a;
    r.q_idx = select.take<float>(T * 512, ok);
    Alloc append = select;
    r.kc = append.take<float>(T * 512, ok);
    r.vc = append.take<float>(T * 512, ok);
    r.idx_raw = append.take<float>(T * 128, ok);
    // KV and indexer appends finish before scoring. Only IDs survive into attention.
    const uint64_t append_bytes = append.used - select.used;
    if (!compact) select = append;
    r.scores = select.take<float>(sel_batch * max_blocks, ok);
    Alloc query = compact ? a : select;
    r.qf = query.take<float>(T * 2 * ZV, ok);
    r.q = query.take<float>(T * ZV, ok);
    // The fallback finishes reading its scratch before the gate writes half rows.
    Alloc gate = query;
    r.gated = gate.take<uint16_t>(T * ZV, ok);
    const uint64_t gate_bytes = gate.used - query.used;
    if (!compact) query = gate;
    r.scratch = query.take<float>(attn_batch * qwada::kernels::qsa_decode_attn_scratch_floats(cap, s), ok);
    r.live = std::max({append.used, select.used, query.used, gate.used});
    r.logical = query.used + (compact ? append_bytes + select.used - a.used + gate_bytes : 0);
    return r;
}
const MmqPlan& mmq_plan() {
    static const MmqPlan plan = [] {
        MmqPlan p;
        const auto& lay = qwada::kernels::cpu::expert_layout();
        const bool on = mmq::built();
        p.packed_hidden = lay.native && core::exp_flag("prefill_compact", 1) == 1 &&
                          std::none_of(lay.fmt.begin(), lay.fmt.end(), [](const auto& f) { return f.tail != 0; });
        const int64_t layers = lay.native ? (int64_t) lay.fmt.size() : lay.n_layers;
        p.layer.assign((size_t) std::max<int64_t>(layers, 0), 0);
        p.fallback = !on || layers <= 0;
        for (int64_t l = 0; on && l < layers; ++l) {
            const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42, dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
            const int ut = lay.native ? lay.fmt[(size_t) l].up_type : 42;
            // a tile on every GPU for these shapes (gate+up: 2 FF rows, or FF each when their types differ; down: N
            // rows), else the FP16 path
            if (!mmq::fits(gt, ut == gt ? 2 * FF : FF) || !mmq::fits(ut, FF) || !mmq::fits(dt, N)) {
                // Q6_K experts never take the FP16 path: a build without their MMQ instance refuses the pack
                if (gt == 14 || dt == 14) {
                    qwada::log::error("qwada", "prefill: layer %lld has Q6_K experts and no MMQ kernel takes them", (long long) l);
                    std::exit(1);
                }
                p.fallback = true;
                continue;
            }
            p.layer[(size_t) l] = 1;
            p.any = true;
            p.gu_max = std::max(p.gu_max, mmq::gu_slot_bytes(gt, ut, FF, N));
            p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, N, FF));
        }
        return p;
    }();
    return plan;
}
// The scale slots of a group buffer (see MMQ_SCALES)
float* grp_scales(uint8_t* grp_d) { return (float*) (grp_d + MMQ_GROUP * mmq_plan().d_max + MMQ_TAIL); }
// Only use the compact layout when every layer of a streamed chunk runs fused.
bool fused_layout(size_t T, bool src) {
    return src && fused_ring() && mmq_plan().any && !mmq_plan().fallback && ring_slots(T) > STAGE && (int64_t) T >= stream_all_min();
}
// Routed rows of a long chunk and those of a short final chunk are never live together.
// Both start with the same FP32 down outputs. A short chunk can put its larger MMQ
// temporaries in the unused tail of the long chunk's outputs.
struct ExpertRows {
    float *dm, *gu, *h, *gate, *up;
    uint16_t* activation;
    uint16_t *xs, *hh;
    void *xq, *hq;
    void *group, *input, *hidden;
    uint64_t combine_end, live_end, end;
    bool inplace;
};
ExpertRows expert_rows(Alloc a, size_t T, int64_t n_expert, bool compact, bool packed_hidden, bool& ok) {
    const MmqPlan& mp = mmq_plan();
    ExpertRows r{};
    // The shared expert finishes on the compute stream before routed rows are written.
    const uint64_t start = a.used;
    Alloc shared = a;
    r.gate = shared.take<float>(T * FF, ok);
    r.up = shared.take<float>(T * FF, ok);
    r.activation = shared.take<uint16_t>(T * FF, ok);
    Alloc full = a;
    r.dm = full.take<float>(T * K * N, ok);
    r.combine_end = full.used;

    const size_t small = compact ? (size_t) (stream_all_min() - 1) : T;
    a.take<float>(small * K * N, ok);
    const uint64_t short_end = a.used;
    const size_t gu = small * K * 2 * FF * sizeof(float);
    const size_t xq = mp.any ? mmq::q8_bytes((int64_t) (small * K), N) : 0;
    const size_t hidden = small * K * FF * sizeof(float);
    // Each MMQ group consumes its gate/up rows before writing its down rows.
    // Keep the fused grouping table separate from the live down outputs.
    const auto rows = (int64_t) (small * K);
    const size_t group = compact ? 0 : fused::group_bytes(rows, (int) n_expert);
    r.inplace = packed_hidden && mp.any && !mp.fallback && 2 * FF <= N && group <= hidden;
    r.xs = mp.fallback ? a.take<uint16_t>(small * K * N, ok) : nullptr;
    r.gu = r.inplace ? r.dm : a.take<float>(gu / sizeof(float), ok);
    r.hh = mp.fallback ? a.take<uint16_t>(small * K * FF, ok) : nullptr;
    uint64_t saved = r.inplace ? Alloc::padded(gu) : 0;
    if (mp.any) {
        r.xq = a.take<uint8_t>(xq, ok);
        const size_t hq = mmq::q8_bytes(rows, FF);
        // Unscaled native MMQ writes SwiGLU straight to Hq. H can hold either routing table.
        const size_t h = packed_hidden ? std::min(hidden, fused::group_bytes(rows, (int) n_expert, true)) : hidden;
        const size_t packed = packed_hidden ? std::max(hq, fused::act_bytes(rows, FF)) : hq;
        const size_t tables = r.inplace ? std::max(h, group) : h;
        r.h = a.take<float>(tables / sizeof(float), ok);
        r.hq = a.take<uint8_t>(packed, ok);
        saved += Alloc::padded(hidden) + Alloc::padded(hq) - Alloc::padded(tables) - Alloc::padded(packed);
    }
    // The PLE projection batch follows the logical buffer capacities. Preserve
    // its GEMM dimensions even when the physical storage overlaps. A whole
    // chunk needs at most T rows, regardless of the remaining scratch.
    uint64_t logical = a.used + saved + (shared.used - start) + (r.combine_end - short_end);
    if (compact) {
        auto take = [&](size_t bytes, size_t mmq_bytes) {
            logical += Alloc::padded(std::max(bytes, mmq_bytes)) - Alloc::padded(mmq_bytes);
            return full.take<uint8_t>(bytes, ok);
        };
        r.group = take(fused::group_bytes((int64_t) (T * K), (int) n_expert), gu);
        r.input = take(fused::act_bytes((int64_t) T, N), xq);
        r.hidden = take(fused::act_bytes((int64_t) (T * K), FF), hidden);
    } else {
        // Mixed packs already reserve full-size MMQ buffers for every layer.
        r.group = r.inplace ? r.h : r.gu;
        r.input = r.xq;
        r.hidden = packed_hidden ? r.hq : r.h;
    }
    r.live_end = std::max({a.used, full.used, shared.used});
    r.end = std::max({r.live_end, a.used + saved, std::min(logical, T * ple_row_bytes())});
    return r;
}

Scratch scratch_plan(size_t T, int64_t n_expert, bool fused, uint64_t attention, bool packed_hidden,
                     uint64_t logical_attention) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * n_expert, ok); a.take<float>(T * K, ok); a.take<int32_t>(T * K, ok); a.take<int32_t>(T * K, ok);
    a.take<int32_t>(T * K, ok);
    a.take<float>(T * N, ok); a.take<float>(T, ok);
    const ExpertRows r = expert_rows(a, T, n_expert, fused, packed_hidden, ok);
    a.used = r.combine_end;
    // The mix reads the scales after both projections have consumed xn16. Keep
    // the scales before xn16 so the mixed expert inputs can reuse its tail.
    a.take<float>(T * HC, ok);
    const uint64_t offset = std::max(a.used, r.live_end);
    a.take<uint16_t>(T * D, ok);
    const uint64_t live = std::max({attention, hc_set_bytes(T), r.live_end, a.used});
    const uint64_t batch_bytes = std::max({live, r.end, logical_attention});
    uint64_t region = batch_bytes;
    if (packed_hidden && live < batch_bytes) {
        // PLE unpacks into the separate mix buffers. Only five aligned FP32
        // arrays occupy the region. Draft KV reuses the two input branches
        // after projection, releasing at least a third of its logical budget.
        const uint64_t rows = std::min<uint64_t>(T, batch_bytes / ple_row_bytes());
        const uint64_t ple = rows * (3 * qwada::kernels::ple_hc_dim() + N + HC) * sizeof(float) + 5 * 255;
        region = std::max({live, ple, batch_bytes - batch_bytes / (r.inplace ? 3 : 8)});
    }
    return {region, offset, batch_bytes, offset < region};
}

static Scratch layer_scratch(size_t T, int64_t n_expert, bool fused, int64_t cap, int64_t max_blocks,
                             int64_t sel_batch, int64_t attn_batch, const qwada::kernels::QsaShapes& s) {
    Alloc a; a.count_only = true; bool ok = true;
    const bool compact = mmq_plan().packed_hidden;
    const auto qsa = qsa_rows(a, T, cap, max_blocks, sel_batch, attn_batch, s, compact, ok);
    return scratch_plan(T, n_expert, fused, std::max(gdn_set_bytes(T), qsa.live), compact, qsa.logical);
}

}

// The drafter's own workspace holds a single window. Longer chunks keep all taps until the last layer.
static uint16_t* take_dmtp(Alloc& o, const core::SessionState& ss, size_t rows, bool& ok) {
    using Draft = core::DFlash2;
    if (!ss.dmtp_prefill || rows <= Draft::window) return nullptr;
    return o.take<uint16_t>(rows * Draft::capture_layers.size() * Draft::hidden, ok);
}

bool Prefill::carve(size_t T, void* alloc, bool resident_only) {
    Impl& m = *impl_;
    Alloc& o = *static_cast<Alloc*>(alloc);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    bool ok = true;
    qwada::kernels::QsaShapes s = qwada::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    m.cap = qwada::kernels::qsa_selection_width(qwada::kernels::kTopkMaxCells, s);
    m.max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    const bool fz = fused_layout(T, m.src != nullptr);
    const Scratch plan = layer_scratch(T, g.n_expert, fz, m.cap, m.max_blocks, m.sel_batch, m.attn_batch, s);
    {
        const uint64_t region = plan.region;
        // Place the largest contiguous buffer before the smaller rows can crowd it out of spare memory.
        uint8_t* base = o.take<uint8_t>(plan.bytes(T), ok);
        if (!base) return false;
        m.region = base;
        m.region_bytes = region;
        m.batch_bytes = plan.batch_bytes;
        Alloc a;
        a.base = base; a.cap = region; a.owned = &m.owned;
        m.qkv = (float*) a.take<uint8_t>(gdn_qkv_bytes(T), ok); m.z = a.take<float>(T * ZV, ok); m.ab = a.take<float>(T * 2 * HV, ok);
        m.gate = a.take<float>(T * HV, ok); m.beta = a.take<float>(T * HV, ok); m.hbuf = a.take<float>(T * C, ok);
        m.y = a.take<float>(T * ZV, ok);
        // The output norm writes the half rows after the recurrence finishes reading the conv rows.
        m.y_h = reinterpret_cast<uint16_t*>(m.hbuf);
        Alloc b;
        b.base = base; b.cap = region; b.owned = &m.owned;
        const auto qsa = qsa_rows(b, T, m.cap, m.max_blocks, m.sel_batch, m.attn_batch, s, mmq_plan().packed_hidden, ok);
        m.Kc = qsa.kc; m.Vc = qsa.vc; m.Qf = qsa.qf; m.q = qsa.q;
        m.idx_raw = qsa.idx_raw; m.q_idx = qsa.q_idx; m.sel_ids = qsa.ids; m.sel_scores = qsa.scores;
        m.attn = qsa.attn; m.attn_h = qsa.gated; m.attn_scratch = qsa.scratch;
        Alloc c;
        c.base = base; c.cap = region; c.owned = &m.owned;
        m.logits = c.take<float>(T * m.g->n_expert, ok); m.w = c.take<float>(T * K, ok); m.ids = c.take<int32_t>(T * K, ok);
        m.slot_dev = c.take<int32_t>(T * K, ok); m.src_dev = c.take<int32_t>(T * K, ok);
        m.shared = c.take<float>(T * N, ok); m.sg = c.take<float>(T, ok);
        const ExpertRows r = expert_rows(c, T, m.g->n_expert, fz, mmq_plan().packed_hidden, ok);
        m.sgate = r.gate; m.sup = r.up; m.sh_h = r.activation;
        m.Dm = r.dm; m.GU = r.gu; m.Xs = r.xs; m.Hh = r.hh;
        m.Xq = r.xq; m.H = r.h; m.Hq = r.hq;
        m.fused_group = r.group; m.fused_input = r.input; m.fused_hidden = r.hidden;
        {
            // The combine writes xn16 and grs while reading Dm, shared and the routing data.
            Alloc h;
            h.base = base; h.cap = region; h.owned = &m.owned;
            m.gated = h.take<float>(T * D, ok); m.lo = h.take<float>(T * LR, ok); m.lo16 = h.take<uint16_t>(T * LR, ok);
            h.used = std::max(h.used, r.combine_end);
            m.grs = h.take<float>(T * HC, ok);
            if (plan.joined) {
                if (plan.mixed_offset < std::max(h.used, r.live_end)) return false;
                m.mixed = reinterpret_cast<float*>(base + plan.mixed_offset);
            }
            m.xn16 = h.take<uint16_t>(T * D, ok);
            m.emb = m.gated;
        }
    }
    m.R = o.take<float>(T * D, ok);
    m.inj = o.take<float>(T * HC, ok);
    if (!plan.joined) m.mixed = o.take<float>(T * N, ok);
    // The output projection or expert combine follows the last read of both half images.
    m.bo = o.take<float>(T * N, ok);
    m.mixed_bf = reinterpret_cast<uint16_t*>(m.bo);
    m.mixed_h = m.mixed_bf ? m.mixed_bf + T * N : nullptr;
    m.steps_dev = o.take<int32_t>(T * qwada::kernels::kStepCount, ok);
    m.dmtp_features = take_dmtp(o, ss, T, ok);
    const MmqPlan& mp = mmq_plan();
    if (!mp.compact_weights()) {
        for (int i = 0; i < DQ; ++i) {
            m.dq_gu[i] = o.take<uint16_t>(2 * FF * N, ok);
            m.dq_d[i] = o.take<uint16_t>(N * FF, ok);
        }
    }
    if (mp.any) {
        m.bounds_dev = o.take<int32_t>((size_t) (2 * (m.g->n_expert + m.g->n_expert / MMQ_GROUP + 2)), ok);
        // The shared expert finishes on the compute stream before the first MMQ gather.
        // The next dense projection follows the last down product on that same stream.
        if (mp.share_gemm()) {
            m.grp_gu = reinterpret_cast<uint8_t*>(m.gemm.scratch());
            m.grp_d = m.grp_gu ? m.grp_gu + mp.down_offset() : nullptr;
        } else {
            m.grp_gu = o.take<uint8_t>(mp.gu_bytes(), ok);
            m.grp_d = o.take<uint8_t>(mp.down_bytes(), ok);
        }
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
    }
    // Keep the same batching and kernel selection even when no expert needs a staging slot.
    m.ring = ring_slots(T);
    m.resident_only = resident_only;
    for (int i = 0; i < m.ring; ++i) {
        m.stage_dev[i] = resident_only ? nullptr : o.take<uint8_t>((size_t) MAXBLOB(), ok);
        m.stage_live[i] = false;                        // a new buffer: nothing of an earlier layout to wait for
        m.used_of[i] = i;
    }
    m.ple_device_bytes = ple_buffer_bytes(T, ss);
    m.ple_emb = reinterpret_cast<float*>(o.take<uint8_t>(m.ple_device_bytes, ok));
    m.ple_norm = o.take<float>((size_t) qwada::kernels::ple_hc_dim(), ok);
    take_stage(o, ss, s, m.stage, ok);
    m.stage_pages = stage_pages(ss);
    m.T = (int64_t) T;
    return ok;
}

bool Prefill::relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err, bool resident_only,
                       void* spare, uint64_t spare_bytes) {
    Impl& m = *impl_;
    if (!m.borrowed || borrow == nullptr || chunk <= 0 || chunk > m.T_max || (spare_bytes && !spare)) {
        err = "prefill: relayout needs borrowed buffers and a chunk of at most " + std::to_string(m.T_max);
        return false;
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess || cudaStreamSynchronize(m.copy) != cudaSuccess ||
        (m.ple_s && cudaStreamSynchronize(m.ple_s) != cudaSuccess)) {
        err = "prefill: relayout: the stream failed";
        return false;
    }
    bool ok = true;
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.spare = static_cast<uint8_t*>(spare);
    o.spare_cap = spare_bytes;
    o.owned = &m.owned;
    uint16_t* gs = o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    void* ws = o.take<uint8_t>(GEMM_WS, ok);
    if (ok) m.gemm.rebind(gs, GEMM_SCRATCH, ws, GEMM_WS);
    if (!ok || !carve((size_t) chunk, &o, resident_only)) {
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit";
        return false;
    }
    return true;
}

int64_t Prefill::chunk() const { return impl_->T; }

void Prefill::set_pinned_share(double share) { g_pinned_share = share; }
void Prefill::set_stream_all_min(int64_t tokens) { g_stream_all_min = tokens; }
void Prefill::set_cpu_pool(kernels::cpu::ExpertPool* pool) { cpu_pool_ = pool; }
void Prefill::set_cpu_share(double share) { impl_->cpu_share_now = std::max(0.0, std::min(share, 1.0)); }
void Prefill::set_ring_depth(int slots) { g_ring_depth = std::max(STAGE + 1, std::min(slots, kPrefillRingDeep)); }
int Prefill::ring_depth() const { return impl_->ring; }
double Prefill::pinned_share() { return g_pinned_share; }

namespace { constexpr uint64_t kSizingSlack = 8u << 20; }   // alignment slack of a borrowed region

static uint64_t layout_bytes(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                             bool with_source, bool resident_only, uint64_t* spare_bytes) {
    // the same allocation sequence as `init`, counted
    sync_dims(g);
    const size_t T = (size_t) chunk;
    bool ok = true;
    Alloc o;
    o.count_only = true;
    if (spare_bytes) o.spare_cap = *spare_bytes;
    o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    o.take<uint8_t>(GEMM_WS, ok);
    auto f = [&](size_t n) { o.take<float>(n, ok); };
    qwada::kernels::QsaShapes s = qwada::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    const int64_t cap = qwada::kernels::qsa_selection_width(qwada::kernels::kTopkMaxCells, s);
    const int64_t max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    const Scratch plan = layer_scratch(T, g.n_expert, fused_layout(T, with_source), cap, max_blocks, 256, 32, s);
    o.take<uint8_t>(plan.bytes(T), ok);
    f(T * D);
    f(T * HC);
    if (!plan.joined) f(T * N);
    f(T * N);
    o.take<int32_t>(T * qwada::kernels::kStepCount, ok);
    take_dmtp(o, ss, T, ok);
    const MmqPlan& mp = mmq_plan();
    if (!mp.compact_weights()) {
        for (int i = 0; i < DQ; ++i) { o.take<uint16_t>(2 * FF * N, ok); o.take<uint16_t>(N * FF, ok); }
    }
    if (mp.any) {
        o.take<int32_t>((size_t) (2 * (g.n_expert + g.n_expert / MMQ_GROUP + 2)), ok);
        if (!mp.share_gemm()) {
            o.take<uint8_t>(mp.gu_bytes(), ok);
            o.take<uint8_t>(mp.down_bytes(), ok);
        }
    }
    if (!resident_only)
        for (int i = 0; i < ring_slots(T); ++i) o.take<uint8_t>((size_t) MAXBLOB(), ok);
    o.take<uint8_t>(ple_buffer_bytes(T, ss), ok);
    f((size_t) qwada::kernels::ple_hc_dim());
    qwada::kernels::KvHostPools stage;
    take_stage(o, ss, s, stage, ok);
    if (spare_bytes) *spare_bytes = o.spare_used;
    // Keep the sizing allowance for the MMQ row map outside the two-region placement.
    const uint64_t mmq_slack = mmq_plan().any ? Alloc::padded(T * K * sizeof(int32_t)) : 0;
    return o.used + mmq_slack + kSizingSlack;
}

uint64_t Prefill::bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                               bool resident_only, uint64_t* spare_bytes) {
    return layout_bytes(g, ss, chunk, true, resident_only, spare_bytes);
}

bool Prefill::layout_fits(const core::ModelGeometry& g, core::SessionState& ss, int64_t chunk, bool with_source,
                          uint64_t* used, uint64_t* capacity, bool resident_only, uint64_t spare_bytes) {
    sync_dims(g);
    Prefill p;
    Impl& m = *p.impl_;
    m.g = &g;
    m.ss = &ss;
    m.src = with_source ? reinterpret_cast<core::ExpertSource*>(alignof(std::max_align_t)) : nullptr;   // only tested for null
    const uint64_t cap = layout_bytes(g, ss, chunk, with_source, resident_only, &spare_bytes) - kSizingSlack;
    bool ok = true;
    Alloc o;
    o.base = reinterpret_cast<uint8_t*>(uint64_t{1} << 20);   // never dereferenced
    o.cap = cap;
    o.spare = reinterpret_cast<uint8_t*>(uint64_t{1} << 40);
    o.spare_cap = spare_bytes;
    o.owned = &m.owned;
    o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    o.take<uint8_t>(GEMM_WS, ok);
    ok = p.carve((size_t) chunk, &o, resident_only) && ok;
    if (used) *used = o.used;
    if (capacity) *capacity = cap;
    return ok && o.used <= cap && o.spare_used == spare_bytes;
}

int64_t Prefill::ring_slots_for(int64_t chunk) { return ring_slots((size_t) chunk); }

}  // namespace qwada::prefill
