#include "experts.hpp"
#include "qwada/models/qwen4exp/prefill/prefill.hpp"
#include "qwada/models/qwen4exp/decode/mtp.hpp"
#include "qwada/models/qwen4exp/decode/native_head.hpp"
#include "qwada/models/qwen4exp/prefill/gemm.hpp"
#include "qwada/prefill/moe_mmq.hpp"
#include "qwada/models/qwen4exp/prefill/kernels.hpp"
#include "qwada/log.hpp"
#include "qwada/core/diag.hpp"
#include <algorithm>
#include <cstring>

namespace qwada::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::resident_table(mmq::Resident& table) const {
    constexpr auto shape = models::qwen4exp::kA3b;
    if (!m.resident_only || stream_all || !use_mmq || !lay.native || ppc || remote_device >= 0 ||
        T >= 2048 || N != shape.embd || FF != shape.ff || g.n_expert != mmq::Resident::capacity ||
        K != shape.top_k || core::exp_flag("qwen4_resident_mmq", 1) != 1 ||
        mmq_gt != GGML_TYPE_IQ4_XS || mmq_ut != mmq_gt || mmq_dt != GGML_TYPE_Q4_K) return false;
    if (fused::group_bytes(T * K, (int) g.n_expert, true) > (size_t) (T * K * FF) * sizeof(float)) return false;
    const auto& fmt = lay.fmt[(size_t) l];
    if (fmt.tail || fmt.up_off != mmq::matrix_bytes(mmq_gt, FF, N) || fmt.down_off % 16) return false;
    // start_stream validated every slot in the resident layout.
    for (int e = 0; e < g.n_expert; ++e) {
        table.blob[e] = m.cache->device_slot(m.host_res[l * g.n_expert + e]);
        if (!table.blob[e] || (uintptr_t) table.blob[e] % 16) return false;
    }
    return true;
}

void Prefill::Run::Chunk::Experts::resident_mmq(mmq::Resident& table) {
    // Fused SwiGLU packs directly into Hq, leaving H for the routing tables.
    const int rows = (int) (T * K);
    uint32_t* hist = m.hist_on ? m.hist + l * g.n_expert : nullptr;
    fused::group(m.ids, rows, (int) K, (int) g.n_expert, m.H, m.slot_dev, m.src_dev, m.cs, hist, &table);
    mmq::quantize(m.mixed, m.src_dev, m.Xq, mmq_gt, N, N, rows, m.cs);
    mmq::resident_products(table, (int) g.n_expert, rows, (int) N, (int) FF, lay.fmt[(size_t) l].down_off,
                           m.Xq, m.GU, m.Hq, m.Dm, m.cs);
    // Like the fused path, count the resident matrices supplied to the launch.
    owner.stats_.experts_resident += g.n_expert;
}

void Prefill::Run::Chunk::Experts::Group::prepare_products() {
    if (use_mmq) {
        // the layer's activations as q8_1 rows in expert order, straight from `mixed`
        mmq::quantize(m.mixed, m.src_dev, m.Xq, mmq_gt, N, N, T * K, m.cs);
        // each group's rows: absolute bounds (gate/up reads the layer's rows), relative ones (down
        // reads the group's own quantized H)
        const size_t n = order.size(), ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
        m.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
        for (size_t j = 0; j < n; ++j) m.bounds_host[j] = m.off[(size_t) order[j]];
        m.bounds_host[n] = (int32_t) rows_local;
        for (size_t g = 0; g < ng; ++g)
            for (size_t i = 0; i <= MMQ_GROUP; ++i)
                m.bounds_host[n + 1 + g * (MMQ_GROUP + 1) + i] =
                    m.bounds_host[std::min(n, g * MMQ_GROUP + i)] - m.bounds_host[g * MMQ_GROUP];
        if (grp_mapped) {
            int32_t* bh = m.grp_host + 3 * m.grp_tk;
            std::memcpy(bh, m.bounds_host.data(), m.bounds_host.size() * 4);
            copy_i32(m.bounds_dev, m.grp_dev + 3 * m.grp_tk, (int64_t) m.bounds_host.size(), m.cs);
        } else {
            cudaMemcpyAsync(m.bounds_dev, m.bounds_host.data(), m.bounds_host.size() * 4,
                            cudaMemcpyHostToDevice, m.cs);
        }
    } else {
        gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
    }
    // multi-GPU: the peer's share, enqueued before the primary's own experts so both cards work at once
}

void Prefill::Run::Chunk::Experts::Group::flush() {
    if (gg.n <= gg.first) return;
    const auto& f = lay.fmt[(size_t) l];
    if (direct_stage) {
        const int last = last_staged_copy(gg_slots, gg_nslots);
        if (last >= 0) cudaStreamWaitEvent(m.cs, m.copied[last], 0);
    } else {
        for (int i = 0; i < gg_nslots; ++i)
            cudaStreamWaitEvent(m.cs, m.copied[gg_slots[i]], 0);
    }
    float* sc = f.tail ? grp_scales(m.grp_d) : nullptr;
    if (!mmq::gather_native_group(gg, f.up_off, mmq_gb, f.down_off, mmq_db, m.grp_gu, mmq_gub,
                                  m.grp_d, mmq_db, m.cs, sc ? f.bytes - f.tail : 0, sc, mmq_ub)) {
        for (int i = gg.first; i < gg.n; ++i) {   // not 16-byte aligned: one at a time
            const uint8_t* b = gg.blob[i];
            if (b == nullptr) continue;   // read in place
            mmq::gather_native(b, b + f.up_off, mmq_gb, b + f.down_off, mmq_db,
                               m.grp_gu + i * mmq_gub, m.grp_d + i * mmq_db, m.cs,
                               sc ? b + f.bytes - f.tail : nullptr, sc ? sc + 4 * i : nullptr, mmq_ub);
        }
    }
    if (!direct_stage) release_slots();
    gg.first = gg.n;
}

void Prefill::Run::Chunk::Experts::Group::release_slots() {
    if (gg_nslots > 0) {
        const int rel = gg_slots[gg_nslots - 1];
        cudaEventRecord(m.used[rel], m.cs);
        for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
    }
    gg_nslots = 0;
}

bool Prefill::Run::Chunk::Experts::Group::compute_mmq(size_t j, const uint8_t* blob_dev, int slot) {
    // gather the expert into its group slot (GGUF blocks, unchanged or converted), or read it where it lies
    const size_t q = j % MMQ_GROUP;
    in_place[q] = mmq_in_place && (slot < 0 || direct_stage) && (uintptr_t) blob_dev % 16 == 0 ? blob_dev : nullptr;
    if (group_gather) {
        gg.blob[q] = in_place[q] != nullptr ? nullptr : blob_dev;
        gg.n = (int) q + 1;
        if (slot >= 0) gg_slots[gg_nslots++] = slot;
        if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
        flush();
        gg = mmq::GatherGroup{};
    } else if (in_place[q] != nullptr) {   // the products read it where it lies
    } else if (lay.native) {
        const auto& f = lay.fmt[(size_t) l];
        mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gb, blob_dev + f.down_off,
                           mmq_db, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs,
                           f.tail ? blob_dev + f.bytes - f.tail : nullptr,
                           grp_scales(m.grp_d) + 4 * q, mmq_ub);
    } else {
        mmq::gather_q2(blob_dev, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs);
    }
    if (slot >= 0 && !group_gather) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
    if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
    // the group's products: gate/up, swiglu, the group's H to q8_1, down
    const size_t j0 = j - q, g = j0 / MMQ_GROUP, n = order.size();
    const int ngx = (int) (q + 1);
    const int64_t r0 = m.bounds_host[j0], nr = m.bounds_host[j + 1] - r0;
    int64_t maxr = 0;
    for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[i]]);
    // the zeroed tail after the group's last expert (see MMQ_TAIL), unless MMQ reads none past a matrix
    if (!mmq_exact) {
        cudaMemsetAsync(m.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, m.cs);
        cudaMemsetAsync(m.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, m.cs);
    }
    // each expert's matrix where the products read it: in place, or its group slot
    bool table = false;
    for (int i = 0; i < ngx; ++i) table = table || in_place[i] != nullptr;
    const size_t up_at = table ? lay.fmt[(size_t) l].up_off : 0, down_at = table ? lay.fmt[(size_t) l].down_off : 0;
    const auto place = [&](mmq::Product& p, uint8_t* grp, size_t stride, size_t at, size_t blob_at) {
        if (table)
            for (int i = 0; i < ngx; ++i)
                p.w_expert[i] = in_place[i] != nullptr ? in_place[i] + blob_at : grp + (size_t) i * stride + at;
    };
    float* base = group_gu(m.GU, m.Dm, r0);
    mmq::Product gu;
    gu.w = m.grp_gu; gu.type = mmq_gt; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = mmq_gub;
    gu.n = ngx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + j0; gu.ids = nullptr;
    gu.total_rows = T * K; gu.max_rows = maxr; gu.dst = base; gu.ld_dst = 2 * FF;
    place(gu, m.grp_gu, mmq_gub, 0, 0);
    if (mmq_ut != mmq_gt) {   // gate rows and up rows of two types: a product each, into the two halves of GU
        gu.w_rows = FF;
        m.mmq_ctx->run(gu, m.cs);
        gu.w = m.grp_gu + mmq_gb; gu.type = mmq_ut; gu.dst = base + FF;
        place(gu, m.grp_gu, mmq_gub, mmq_gb, up_at);
    }
    m.mmq_ctx->run(gu, m.cs);
    const bool scaled = lay.native && lay.fmt[(size_t) l].tail != 0;
    if (lay.native && !scaled) {
        mmq::swiglu_quantize(base + r0 * 2 * FF, m.Hq, mmq_dt, nr, FF, m.cs);
    } else {
        mmq::swiglu(base + r0 * 2 * FF, m.H + r0 * FF, nr, FF, !lay.native, m.cs,
                    scaled ? grp_scales(m.grp_d) : nullptr,
                    m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1), ngx);
        mmq::quantize(m.H + r0 * FF, nullptr, m.Hq, mmq_dt, FF, FF, nr, m.cs);
    }
    mmq::Product dn;
    dn.w = m.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = FF; dn.expert_bytes = mmq_db;
    dn.n = ngx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
    dn.ids = nullptr; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = m.Dm + r0 * N;
    dn.ld_dst = N;
    place(dn, m.grp_d, mmq_db, 0, down_at);
    m.mmq_ctx->run(dn, m.cs);
    if (direct_stage) release_slots();
    return true;

}

}  // namespace qwada::prefill
