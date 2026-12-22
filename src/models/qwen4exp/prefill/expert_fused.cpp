#include "experts.hpp"
#include "qwada/models/qwen4exp/prefill/prefill.hpp"
#include "qwada/models/qwen4exp/decode/mtp.hpp"
#include "qwada/models/qwen4exp/prefill/moe_fused.hpp"
#include "qwada/models/qwen4exp/prefill/moe_fused_iq.hpp"
#include "qwada/models/qwen4exp/prefill/kernels.hpp"
#include "qwada/core/peer_experts.hpp"
#include <algorithm>
#include <cmath>

namespace qwada::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::fused() {
    if (static bool said = false; !said) {
        said = true;
        qwada::log::info("qwada", "prompt experts on the fused int8 kernels");
    }
    // the layer's input to int8 once per token; the rows of each expert from the router's ids
    const void* input = m.fused_input;
    if (packed_input) input = m.mixed;
    else if (fused_nat) fused::quantize_act_native(m.mixed, T, N, m.fused_input, m.cs);
    else fused::quantize_act(m.mixed, T, N, m.fused_input, m.cs);
    uint32_t* hist = m.hist_on ? m.hist + l * m.g->n_expert : nullptr;
    fused::group(m.ids, T * K, (int) K, (int) m.g->n_expert, m.fused_group, m.slot_dev, m.src_dev, m.cs, hist);
    // launches over the experts in id order, each at most kMaxBatch experts of which at most a
    // third of the ring streamed: the next batch's blobs arrive while one computes.  An expert
    // the routing did not pick has no tiles; its ring slot is given back with its batch.
    const size_t per = (size_t) std::max(1, m.ring / 3);
    size_t k = seq_start[(size_t) l];
    const size_t kend = seq_start[(size_t) l + 1];
    if (kend - k > chunk.stream_prefix) {
        // The first grouping table holds the row counts. The issuer reads them
        // before publishing this layer's last slot, before the next group.
        copy_i32(m.grp_dev, static_cast<const int32_t*>(m.fused_group), m.g->n_expert, m.cs);
        if (cudaEventRecord(m.picks_ready, m.cs) != cudaSuccess) {
            err = "prefill: cannot record the expert counts";
            return false;
        }
        chunk.counts_layer.store(l, std::memory_order_release);
    }
    for (int32_t e = 0; e < m.g->n_expert;) {
        fused::Batch b;
        b.e0 = e;
        const size_t k0 = k;
        for (; e < m.g->n_expert && e - b.e0 < fused::kMaxBatch; ++e) {
            if (k < kend && seq[k].e == e) {
                if (k - k0 == per) break;
                b.blob[e - b.e0] = m.stage_dev[k % (size_t) m.ring];
                ++k;
            } else {                  // not streamed: resident (the walk streams all others)
                b.blob[e - b.e0] = m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]);
                // counted whether routed or not (the routing stays on the GPU): at a streamed
                // chunk's size (>= 1024 tokens x 10 of 512) nearly every expert is routed
                ++owner.stats_.experts_resident;
            }
        }
        b.e1 = e;
        if (k > k0) {
            // one copy stream, in order: the batch's last blob covers the others
            wait_issued(k - 1);
            cudaStreamWaitEvent(m.cs, m.copied[(k - 1) % (size_t) m.ring], 0);
        }
        if (fused_nat) {
            const auto& f = lay.fmt[(size_t) l];
            const fused::NativeGeom ng{f.gu_type, f.d_type, f.gu_row, f.d_row, f.up_off, f.down_off, f.up_type, f.up_row};
            fused::experts_native(b, ng, (int) m.g->n_expert, T * K, m.fused_group, input, m.src_dev, m.fused_hidden,
                                  m.Dm, m.cs);
        } else {
            fused::experts(b, (int) m.g->n_expert, T * K, m.fused_group, m.fused_input, m.src_dev, m.fused_hidden, m.Dm, m.cs);
        }
        if (k > k0) {
            // The batch finishes all its slots together. Publish the event before returning them to the issuer.
            const int rel = (int) ((k - 1) % (size_t) m.ring);
            if (cudaEventRecord(m.used[rel], m.cs) != cudaSuccess) {
                err = "prefill: cannot record the staging batch";
                return false;
            }
            for (size_t kk = k0; kk < k; ++kk) m.used_of[kk % (size_t) m.ring] = rel;
            consumed = k;
            give_back(consumed);
        }
    }
    return true;
}

}  // namespace qwada::prefill
