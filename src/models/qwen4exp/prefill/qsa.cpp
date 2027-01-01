#include "run.hpp"
#ifdef QWADA_QSA_CUTLASS
#include "qsa_cutlass.hpp"
#include "qwada/kernels/dequant_bf16.hpp"
#endif
#include "qwada/models/qwen4exp/prefill/prefill.hpp"
#include "qwada/models/qwen4exp/decode/mtp.hpp"
#include "qwada/models/qwen4exp/decode/layout.hpp"
#include "qwada/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "qwada/models/qwen4exp/kernels/qsa.hpp"
#include "qwada/models/qwen4exp/kernels/kv_stream.hpp"
#include "qwada/models/qwen4exp/kernels/kv_q4.hpp"
#include "qwada/models/qwen4exp/decode/layer.hpp"
#include "qwada/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "qwada/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "qwada/models/qwen4exp/kernels/qsa_select.hpp"
#include "qwada/models/qwen4exp/kernels/qsa_two_pass.hpp"
#include "qwada/core/diag.hpp"
#include "qwada/log.hpp"
#include "qwada/models/qwen4exp/prefill/kernels.hpp"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <string>

namespace qwada::prefill {
using namespace detail;

namespace {
constexpr int64_t kSelectRows = 4096;  // the most queries of a two-pass selection call
constexpr int64_t kKvShipRows = 512;   // from here a chunk's cells reach the host copy by a transfer beside the layers
}

// one session's queries: the cells each of them reads (sel_ids)
bool Prefill::Run::Chunk::qsa_select(const Segment& r) {
    const core::QsaState& st = r.ss->qsa_states[qsa_index];
    const float* q_idx = m.q_idx + r.at * 512;
    int32_t* sel_ids = m.sel_ids + r.at * m.cap;
    const int32_t* steps_dev = m.steps_dev + r.at * qwada::kernels::kStepCount;
    // A query's scores are a row of the chunk's last query's block count (the most any query of the chunk has: they
    // rise with the position), so the scores buffer holds as many queries at a time as fit at that pitch.
    const int64_t pitch = (int64_t) m.steps_host[(size_t) ((r.at + r.n - 1) * qwada::kernels::kStepCount +
                                                           qwada::kernels::kStepNBid)] + 1;
    // In the compact layout nothing behind the scores is live during the selection: they take the rest of the region.
    int64_t floats = m.sel_batch * m.max_blocks;
    if (m.Qf == m.q_idx)
        floats = std::max(floats, (int64_t) ((m.region + m.region_bytes) - (uint8_t*) m.sel_scores) / (int64_t) sizeof(float));
    const int64_t most = pitch >= qwada::kernels::two_pass::kMinBlocks ? kSelectRows : r.n;
    const int64_t per = std::max<int64_t>(m.sel_batch, std::min<int64_t>({r.n, most, floats / pitch}));
    // A call whose last query has two_pass::kMinBlocks blocks or more takes the two-pass scores (qsa_two_pass.hpp):
    // qsa_two_pass_topk returns the cells qsa_block_topk returns from the 3xTF32 row.  Its scratch is m.attn, which
    // only the attention below writes; the key norms are this layer's and chunk's (the appends above are complete).
    // --exp qsa_select_3x=1 scores every call in 3xTF32; --exp qsa_two_pass_check=1 compares each two-pass call with
    // the 3xTF32 scores and ids of the same queries (the counts are logged at the prompt's end).
    namespace tp = qwada::kernels::two_pass;
    static const bool tp_off = qwada::core::exp_flag("qsa_select_3x", 0) != 0;
    static const bool tp_check = !tp_off && qwada::core::exp_flag("qsa_two_pass_check", 0) != 0;
    static const bool tp_sparse =
        core::exp_flag("qsa_sparse_scores", models::qwen4exp::shape_is_flash() ? 0 : 1) != 0;
    const int64_t tp_cap = std::min(per, r.n);
    const uint64_t tp_bytes = (uint64_t) T * ZV * sizeof(float);
    const bool tp_ok = !tp_off && pitch >= tp::kMinBlocks &&
                       qwada::kernels::qsa_two_pass_keys(st.idx_pooled, pitch - 1, tp_cap, pitch, m.attn, tp_bytes,
                                                          m.cs);
    for (int64_t t0 = 0; t0 < r.n; t0 += per) {
        const int64_t nb = std::min(per, r.n - t0);
        const int32_t* steps0 = steps_dev + t0 * qwada::kernels::kStepCount;
        // the grid reaches the batch's last query's n_bid
        const int64_t active = (int64_t) m.steps_host[(size_t) ((r.at + t0 + nb - 1) * qwada::kernels::kStepCount +
                                                                qwada::kernels::kStepNBid)] + 1;
        const bool tp_call = tp_ok && active >= tp::kMinBlocks &&
                             qwada::kernels::qsa_block_scores_two_pass(st.idx_pooled, st.idx_dead, q_idx + t0 * 512,
                                                                        steps0, nb, tp_cap, pitch, s, m.sel_scores,
                                                                        m.attn, tp_bytes, m.cs, active, tp::kListBlocks,
                                                                        tp_sparse);
        // the scores on tensor cores (3xTF32: FP32-level, not bitwise)
        if (!tp_call && !qwada::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_dead, q_idx + t0 * 512,
                                                                         steps0, nb, pitch, s, m.sel_scores, m.cs,
                                                                         active))
            qwada::kernels::qsa_block_scores(st.idx_pooled, st.idx_dead, q_idx + t0 * 512, steps0, nb,
                                              pitch, s, m.sel_scores, m.cs, active);
        if (tp_call)
            qwada::kernels::qsa_two_pass_topk(m.sel_scores, steps0, nb, tp_cap, pitch, m.cap, s,
                                               sel_ids + t0 * m.cap, m.attn, tp_bytes, m.cs, active);
        else
            qwada::kernels::qsa_block_topk(m.sel_scores, steps0, nb, pitch, m.cap, s, sel_ids + t0 * m.cap, m.cs,
                                            active);
        if (tp_call && tp_check) {
            // this stage's own buffers, on its own card (a layer split runs one Prefill per card), freed with m.owned
            if (nb * pitch > m.tp_ref_floats) {
                float* sc = nullptr;
                int32_t* ids = nullptr;
                const bool ok =
                    cudaMalloc((void**) &sc, (size_t) floats * sizeof(float)) == cudaSuccess &&
                    cudaMalloc((void**) &ids, (size_t) kSelectRows * (size_t) m.cap * sizeof(int32_t)) == cudaSuccess;
                if (sc) m.owned.push_back(sc);
                if (ids) m.owned.push_back(ids);
                if (!ok) {
                    err = "qsa_two_pass_check: no room for its buffers";
                    return false;
                }
                m.tp_ref_floats = floats;
                m.tp_ref_sc = sc;
                m.tp_ref_ids = ids;
            }
            if (!qwada::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_dead, q_idx + t0 * 512, steps0, nb, pitch,
                                                      s, m.tp_ref_sc, m.cs, active)) {
                err = "qsa_two_pass_check: the tensor-core scorer did not run";
                return false;
            }
            qwada::kernels::qsa_block_topk(m.tp_ref_sc, steps0, nb, pitch, m.cap, s, m.tp_ref_ids, m.cs, active);
            if (!qwada::kernels::qsa_two_pass_check(m.sel_scores, sel_ids + t0 * m.cap, m.tp_ref_sc, m.tp_ref_ids,
                                                     steps0, nb, tp_cap, pitch, m.cap, m.attn, m.cs,
                                                     tp_sparse && active >= tp::kListBlocks ? tp_bytes : 0)) {
                static std::atomic<bool> said{false};
                if (!said.exchange(true))
                    qwada::log::warn("qwada prefill", "qsa_two_pass_check: %lld blocks are too many to check",
                                      (long long) pitch);
            }
        }
    }
    return true;
}

bool Prefill::Run::Chunk::qsa(const core::LayerView& v) {
    // ======================= QSA =======================
    // One prompt's rows, or several prompts' one after another; their sessions store K/V the same way.
    const auto state_of = [&](const Segment& r) -> const core::QsaState& { return r.ss->qsa_states[qsa_index]; };
    const core::QsaState& st = state_of(segments.front());
    const core::WeightRef *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                          *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                          *wik = need(v, "indexer.k_proj.weight", err),
                          *wiq = need(v, "indexer.q_proj.weight", err),
                          *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                          *wiqn = need(v, "indexer.q_norm.weight", err),
                          *wikn = need(v, "indexer.k_norm.weight", err);
    if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
    // Read the BF16 indexer inputs before the wider FP16 products.
    if (!bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T, v.name("indexer.k_proj.weight"), err)) return false;
    if (!bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T, v.name("indexer.q_proj.weight"), err)) return false;
    if (!native_proj(m.gemm, wk, m.mixed_h, m.Kc, T, v.name("attn_k.weight"), err)) return false;
    if (!native_proj(m.gemm, wv, m.mixed_h, m.Vc, T, v.name("attn_v.weight"), err)) return false;
    // The compact layout reuses the indexer rows for Q. The half input stays live through selection.
    const bool defer_q = m.Qf == m.q_idx;
    bool fused_q = false;
    const auto project_q = [&] {
#ifdef QWADA_QSA_CUTLASS
        const auto& scaling = qwada::kernels::rope_scaling();
        if (segments.size() == 1 && qsa_q_cutlass_rows(T) && core::exp_flag("qsa_cutlass", 1) == 1 && wq->native_data &&
            wq->ne0 == N && wq->ne1 == NH * 512 && m.gemm.scratch() && m.gemm.scratch_elems() >= N * wq->ne1 &&
            !qwada::kernels::rope_scaling_invalid(scaling)) {
            auto* weights = m.gemm.scratch();
            qwada::kernels::dequant_f16(wq->native_type, wq->native_data, 0, wq->ne1, N, weights, m.cs);
            // The attention buffer is idle on either side of selection.
            if (!qsa_q_cutlass(m.mixed_h, weights, (const float*) wqn->data, m.Qf, m.q, m.attn,
                               (int) T, p0, EPS, scaling, m.cs)) {
                err = "prefill: fused QSA query projection failed";
                return false;
            }
            fused_q = true;
            return true;
        }
#endif
        return native_proj(m.gemm, wq, m.mixed_h, m.Qf, T, v.name("attn_q.weight"), err);
    };
    if (!defer_q && !project_q()) return false;
    rms_rows(m.Kc, (const float*) wkn->data, T * 2, 256, 256, EPS, m.cs);
    for (const Segment& r : segments)
        rope(m.Kc + r.at * 512, r.n, 2, 256, 512, r.p0, qwada::kernels::rope_scaling(), m.cs);
    // KV streaming: a chunk that ends within the layer's VRAM pool reads its cells there.  Past it, the cells [0, p0)
    // come in from the host copy: all of them to the staging pool, or by block (set_kv_by_block) the ones the queries
    // select, to the VRAM slots.  The chunk's cells go to the host copy, the staging pool, and the slots of resident blocks
    if (!core::qsa_kv_at_home(st, p0 + T) && core::qsa_kv_pool_covers(st, p0 + T) && segments.size() == 1)
        core::qsa_kv_reload(st, g, p0, m.cs);
    const bool away = !core::qsa_kv_at_home(st, p0 + T);
    const bool by_block = away && m.kv_by_block && st.kv_mode == 1 && segments.size() == 1;
    const bool staged = away && !by_block;
    if (by_block) (void) core::qsa_kv_window(st, p0 + T);
    if (staged && p0 + T > m.stage_pages * s.page_size) {
        err = "prefill: the staging buffers do not hold the chunk's K/V";
        return false;
    }
    // a long chunk at home writes its slots, and the link's own engine takes the cells to the host copy from there while
    // the next layers run; a later stage reads its layers' host copies itself, so there the append writes them
    bool ship = core::qsa_kv_in_ram(st) && !away && T >= kKvShipRows && LB == 0 && LE == g.n_layers && remote_device < 0 && !m.pp;
    if (ship) {
        cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
        ship = cudaStreamIsCapturing(m.cs, &capturing) == cudaSuccess && capturing == cudaStreamCaptureStatusNone &&
               (m.kv_out != nullptr || cudaStreamCreateWithFlags(&m.kv_out, cudaStreamNonBlocking) == cudaSuccess) &&
               (m.kv_ev != nullptr || cudaEventCreateWithFlags(&m.kv_ev, cudaEventDisableTiming) == cudaSuccess);
    }
    if (away && m.kv_out != nullptr) {   // the cells before the chunk have reached the host copy
        cudaEventRecord(m.kv_ev, m.kv_out);
        cudaStreamWaitEvent(m.cs, m.kv_ev, 0);
    }
    if (staged) {
        qwada::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), st.host,
                                            core::qsa_kv_format(st),
                                            (p0 + s.page_size - 1) / s.page_size, s, m.cs);
    }
    if (st.kv_hybrid) {   // K8V4: K INT8 unrotated, V rotated Q4_0 (only V and the output rotate)
        qwada::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
    } else if (st.kv_rot) {   // rotated K and V (kv_q4.hpp), the queries below too, the output back
        qwada::kernels::fwht256_inplace_cuda(m.Kc, T * 2, m.cs);
        qwada::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
    }
    for (const Segment& r : segments) {
        const core::QsaState& to = state_of(r);
        core::qsa_kv_wrote(to, r.p0 + r.n);
        const float *keys = m.Kc + r.at * 512, *values = m.Vc + r.at * 512;
        const qwada::kernels::KvHostPools* stage = staged ? &m.stage : nullptr;
        const qwada::kernels::KvHostPools* host = ship || !core::qsa_kv_in_ram(to) ? nullptr : &to.host;
        if (to.kv_hybrid) {
            kv_append(keys, keys, r.n, r.p0, to.page_table, s.page_size, nullptr, nullptr,
                      to.k_q, to.k_q, to.k_scale, to.k_scale, m.cs, nullptr,   // mode 0: no host mirror
                      stage);
            qwada::kernels::kv_append_q4(to.v_q4, to.v_q4, to.page_table, r.p0, r.n, values, values, s, m.cs, nullptr, stage);
        } else if (to.kv_q4) {
            qwada::kernels::kv_append_q4(to.k_q4, to.v_q4, to.page_table, r.p0, r.n, keys, values, s, m.cs, host, stage);
        } else {
            kv_append(keys, values, r.n, r.p0, to.page_table, s.page_size, to.kv_int8 ? nullptr : to.k_pool,
                      to.kv_int8 ? nullptr : to.v_pool, to.k_q, to.v_q, to.k_scale, to.v_scale, m.cs,
                      host, stage);
        }
    }
    if (ship) {
        cudaEventRecord(m.kv_ev, m.cs);
        cudaStreamWaitEvent(m.kv_out, m.kv_ev, 0);
        for (const Segment& r : segments) {
            const core::QsaState& to = state_of(r);
            if (!core::qsa_kv_in_ram(to)) continue;
            qwada::kernels::kv_stage_to_host(core::qsa_attn_pools(to), to.host, core::qsa_kv_format(to),
                                              (r.p0 + r.n + s.page_size - 1) / s.page_size, s, m.kv_out, r.p0 / s.page_size);
        }
    }
    const auto prepare_q = [&] {
        for (const Segment& r : segments)
            if (!fused_q)
                q_norm_rope(m.Qf + r.at * 2 * ZV, (const float*) wqn->data, EPS, m.q + r.at * ZV, r.n, r.p0,
                            qwada::kernels::rope_scaling(), m.cs);
        if (st.kv_rot) qwada::kernels::fwht256_inplace_cuda(m.q, T * NH, m.cs);
    };
    if (!defer_q) prepare_q();
    rms_rows(m.q_idx, (const float*) wiqn->data, T * 4, 128, 128, EPS, m.cs);
    // the indexer appends, token by token; then scores + selection for many queries at once:
    // a query reads completed blocks (final once completed) and `dead` for its own tail block
    // the chunk's appends in three launches instead of one per token (the same end state:
    // the queries below read it only after the whole chunk is appended: the scores reuse the appended rows' buffer).
    for (const Segment& r : segments) {
        const core::QsaState& to = state_of(r);
        rope(m.q_idx + r.at * 512, r.n, 4, 128, 512, r.p0, qwada::kernels::rope_scaling(), m.cs);
        const qwada::kernels::QsaIndexerBuffers ib{to.idx_tail, to.idx_dead, to.idx_pooled, to.idx_block_pos};
        try {
            const auto append = [&](int64_t at, int64_t rows) {
                qwada::kernels::native_qsa_indexer_append_batch(m.idx_raw + (r.at + at) * 128, rows, r.p0 + at, 0,
                                                                 (const float*) wikn->data, EPS, ib, s, to.max_cells,
                                                                 qwada::kernels::rope_scaling(), m.cs);
            };
            if (mark > 0) {
                append(0, mark);
                const core::QsaState& kept = owner.mark_.to->qsa_states[&to - ss.qsa_states];
                keep(kept.idx_tail, to.idx_tail, (size_t) (s.idx_block - 1) * 128 * sizeof(float));
                keep(kept.idx_dead, to.idx_dead, 128 * sizeof(float));
                keep(kept.idx_block_pos, to.idx_block_pos, sizeof(int32_t));
            }
            append(std::max<int64_t>(mark, 0), r.n - std::max<int64_t>(mark, 0));
        } catch (const std::exception& e) { err = std::string("prefill indexer: ") + e.what(); return false; }
    }
    for (const Segment& r : segments)
        if (!qsa_select(r)) return false;
    if (defer_q) {
        if (!project_q()) return false;
        prepare_q();
    }
    const auto pools_for = [&](const Segment& r) {
        return staged ? pools_of(m.stage, m.ident_table) : core::qsa_attn_pools(state_of(r));
    };
    // the whole chunk on tensor cores, one block per (query, KV head), FP32-level
    // accuracy but not bitwise (qsa_prompt_attn.hpp). Q4_0 KV (or a shape it does not take): the
    // decode kernel, 32 queries at a time (K8V4 runs the tensor kernel's mode 3: INT8 K,
    // V dequantized from its q4_0 blocks to fp16 at gather).  Unrotated int8 KV: the kernel applies the output gate
    // itself (gate_attn's bits), so the FP32 output is neither written nor read back.
    std::vector<Segment> groups = segments;
    if (by_block) {   // as many queries at a time as the slots and the miss list hold the blocks of
        const int64_t blocks = m.cap / s.page_size + 2;
        const int64_t most = std::max<int64_t>(1, std::min(st.map.n_miss, st.home != nullptr ? st.home->live : st.n_slots) / blocks);
        groups.clear();
        for (int64_t t0 = 0; t0 < T; t0 += most) {
            Segment r = segments.front();
            r.at += t0; r.p0 += t0; r.n = std::min<int64_t>(most, T - t0);
            groups.push_back(r);
        }
    }
    const auto fetch = [&](const Segment& r) {
        if (by_block)
            core::qsa_kv_resolve(st, g, m.sel_ids + r.at * m.cap, m.steps_dev + r.at * qwada::kernels::kStepCount, r.n, m.cap, m.cs);
    };
    bool gated = !st.kv_rot && !st.kv_hybrid;
    for (const Segment& r : groups) {
        if (!gated) break;
        fetch(r);
        gated = qwada::kernels::qsa_prompt_attn_batch_gated(
            m.q + r.at * ZV, pools_for(r), m.sel_ids + r.at * m.cap, m.steps_dev + r.at * qwada::kernels::kStepCount, m.cap, s,
            m.Qf + r.at * 2 * ZV, m.attn_h + r.at * ZV, r.n, m.cs);
    }
    if (!gated) {
        for (const Segment& r : groups) {
            fetch(r);
            const auto pools = pools_for(r);
            const auto* steps = m.steps_dev + r.at * qwada::kernels::kStepCount;
            if (qwada::kernels::qsa_prompt_attn_batch(m.q + r.at * ZV, pools, m.sel_ids + r.at * m.cap, steps, m.cap, s,
                                                       m.attn + r.at * ZV, r.n, m.cs)) continue;
            for (int64_t t0 = 0; t0 < r.n; t0 += m.attn_batch)
                qwada::kernels::qsa_decode_attn_batch(m.q + (r.at + t0) * ZV, pools, m.sel_ids + (r.at + t0) * m.cap,
                                                       steps + t0 * qwada::kernels::kStepCount, m.cap, s, m.attn_scratch,
                                                       m.attn + (r.at + t0) * ZV, std::min(m.attn_batch, r.n - t0), m.cs);
        }
        if (st.kv_rot || st.kv_hybrid) qwada::kernels::fwht256_inplace_cuda(m.attn, T * NH, m.cs);
        gate_attn(m.attn, m.Qf, m.attn_h, T, m.cs);
    }
    if (!native_proj(m.gemm, wo, m.attn_h, m.bo, T, v.name("attn_output.weight"), err)) return false;
    ++qsa_index;
    return true;
}

void log_two_pass_counts(cudaStream_t cs) {
    namespace tp = qwada::kernels::two_pass;
    unsigned long long c[tp::kStatCount] = {};
    if (!qwada::kernels::qsa_two_pass_stats(c, true, cs) || c[tp::kStCalls] == 0) return;
    const unsigned long long sparse = c[tp::kStQueries], kept = sparse - c[tp::kStFull];
    qwada::log::info("qwada prefill", "two-pass QSA select: %llu calls, %llu queries (%llu blocks) in single-pass FP16, "
                      "%llu blocks again in 3xTF32 (%.1f a query, max %llu), %llu queries flagged (%llu 16-query tiles "
                      "in full), %llu selecting every cell; candidates %.0f a query (max %llu); top-k from the short "
                      "list for %llu queries (longest %llu)",
                      c[tp::kStCalls], sparse, c[tp::kStBlocks], c[tp::kStBand],
                      kept ? (double) c[tp::kStBand] / (double) kept : 0.0, c[tp::kStBandMax], c[tp::kStFull],
                      c[tp::kStFullTiles], c[tp::kStIdentity], kept ? (double) c[tp::kStCand] / (double) kept : 0.0,
                      c[tp::kStCandMax], c[tp::kStListed], c[tp::kStListMax]);
    if (c[tp::kChkQueries] == 0) return;
    const uint32_t rb = (uint32_t) c[tp::kChkRatioMax];
    float ratio = 0.0f;
    std::memcpy(&ratio, &rb, 4);
    qwada::log::info("qwada prefill", "two-pass check: %llu queries, %llu with ids not the 3xTF32 scorer's (%llu ids); "
                      "scored again: %llu of %llu blocks not the 3xTF32 score bit for bit; kept: %llu of %llu "
                      "single-pass scores outside the bound, the largest |S1 - S3| / bound %.4g",
                      c[tp::kChkQueries], c[tp::kChkIdQueries], c[tp::kChkIdEntries], c[tp::kChkRescoredDiff],
                      c[tp::kChkRescored], c[tp::kChkKeptOut], c[tp::kChkKept], (double) ratio);
}

}  // namespace qwada::prefill
