#include "run.hpp"
#include "layout.hpp"
#include "qwada/models/qwen4exp/shape.hpp"
#include "qwada/models/qwen4exp/prefill/prefill.hpp"
#include "qwada/models/qwen4exp/decode/mtp.hpp"
#include "qwada/core/progress.hpp"
#include "qwada/core/on_device.hpp"
#include "qwada/kernels/cpu/expert_layout.hpp"
#include "qwada/models/qwen4exp/geometry.hpp"
#include "qwada/models/qwen4exp/decode/native_head.hpp"
#include "qwada/core/peer_experts.hpp"
#include "qwada/log.hpp"
#include <algorithm>
#include <thread>
#include <utility>
#include <vector>

namespace qwada::prefill {
using namespace detail;

bool Prefill::Run::Chunk::start_stream() {
    if (m.resident_only) {
        if (!m.cache || !m.host_res || std::any_of(m.host_res + LB * g.n_expert, m.host_res + LE * g.n_expert,
                                                  [](int32_t slot) { return slot < 0; })) {
            err = "prefill: missing expert in resident layout";
            return false;
        }
        if (stream_all) seq_start.assign((size_t) g.n_layers + 1, 0);
        return true;
    }
    if (stream_all) {
        seq_start.assign((size_t) g.n_layers + 1, 0);
        std::vector<Stager::Job> js;
        for (int64_t l = LB; l < LE; ++l) {
            seq_start[(size_t) l] = seq.size();
            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                if (ppc && ppc->peer && ppc->peer->has(l, e)) continue;   // multi-GPU: computed on (or read from) the peer
                int job = -1;
                const uint8_t* b = nullptr;
                if (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(l, e)) {   // no host copy: from the peer
                    seq.push_back({(int32_t) l, e, nullptr, -1, m.ring_peer->slot_ptr(l, e)});
                    continue;
                }
                if (const uint8_t* rp = remote_blob(l, e)) {   // no pinned host copy: from the other card's cache
                    seq.push_back({(int32_t) l, e, nullptr, -1, rp});
                    continue;
                }
                {
                    b = m.src->blob(l, e);
                    if (!b) { err = "prefill: expert source has no blob"; return false; }
                    if (!m.src->pinned(l, e)) {
                        job = (int) js.size();
                        js.push_back(make_job(*m.src, l, e, b, (size_t) lay0.blob_bytes(l)));
                    }
                }
                seq.push_back({(int32_t) l, e, b, job, nullptr});
            }
        }
        for (int64_t l = LE; l <= g.n_layers; ++l) {
            seq_start[(size_t) l] = seq.size();
        }
        m.stager->start(std::move(js));
    }
    chunk_stager_done.st = stream_all ? m.stager.get() : nullptr;
    peer_async = remote_device >= 0 && m.peer_stage.setup(remote_device, (size_t) MAXBLOB());
    if (threaded_issue) {
        issuer = std::thread([this] {
            const core::OnDevice od(m.device);
            // With a full pinned mirror, consecutive blobs can share one pitched transfer.
            // On longer chunks compute already hides the individual copies.
            const auto* file = dynamic_cast<const core::FileExpertSource*>(m.src);
            const bool group = models::qwen4exp::shape_is_flash() && T <= kDeepRingTokens && m.borrowed &&
                               LB == 0 && LE == g.n_layers && !m.pp && !m.ring_peer && remote_device < 0 &&
                               file && file->complement_ready() && file->pinned_bytes() == file->expert_bytes();
            const size_t pitch = Alloc::padded((size_t) MAXBLOB());
            for (size_t idx = 0; idx < seq.size();) {
                while (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                    if (a_stop.load(std::memory_order_acquire)) return;
                    std::this_thread::yield();
                }
                const StreamEntry& en = seq[idx];
                const int sl = (int) (idx % (size_t) m.ring);
                const auto th = Clock::now();
                const size_t bytes = (size_t) lay0.blob_bytes(en.l);
                int count = 1;
                if (group && !en.pdev && en.job < 0) {
                    // Stay within released slots, one layer and one contiguous stretch of the ring.
                    const size_t end = std::min(seq.size(), a_consumed.load(std::memory_order_acquire) + (size_t) m.ring);
                    for (; count < 8 && sl + count < m.ring && idx + count < end; ++count) {
                        const auto& next = seq[idx + count];
                        if (next.l != en.l || next.job >= 0 || next.pdev ||
                            (uintptr_t) next.blob != (uintptr_t) en.blob + count * bytes ||
                            (uintptr_t) m.stage_dev[sl + count] != (uintptr_t) m.stage_dev[sl] + count * pitch) break;
                    }
                }
                int prev = -1;
                for (int i = sl; i < sl + count; ++i) {
                    if (!m.stage_live[i] || m.used_of[i] == prev) continue;
                    prev = m.used_of[i];
                    cudaStreamWaitEvent(m.copy, m.used[prev], 0);
                }
                if (en.pdev != nullptr) {
                    if (peer_async) m.peer_stage.copy(m.stage_dev[sl], en.pdev, bytes, m.copy);
                    else cudaMemcpyPeerAsync(m.stage_dev[sl], m.device, en.pdev, remote_device, bytes, m.copy);
                    ++iss_dma;
                } else if (en.job < 0) {
                    if (count == 1 || cudaMemcpy2DAsync(m.stage_dev[sl], pitch, en.blob, bytes, bytes, count,
                                                        cudaMemcpyHostToDevice, m.copy) != cudaSuccess) {
                        for (int j = 0; j < count; ++j)
                            cudaMemcpyAsync(m.stage_dev[sl + j], seq[idx + j].blob, bytes, cudaMemcpyHostToDevice, m.copy);
                    }
                    iss_dma += count;
                } else {
                    const uint8_t* hb = m.stager->wait(en.job);
                    cudaMemcpyAsync(m.stage_dev[sl], hb, bytes, cudaMemcpyHostToDevice, m.copy);
                    m.stager->issued_one(en.job, m.copy);
                }
                for (int i = sl; i < sl + count; ++i) {
                    cudaEventRecord(m.copied[i], m.copy);
                    m.stage_live[i] = true;
                }
                iss_ms += ms_since(th);
                iss_streamed += count;
                idx += count;
                a_issued.store(idx, std::memory_order_release);
            }
        });
    }
    return true;
}

}  // namespace qwada::prefill
