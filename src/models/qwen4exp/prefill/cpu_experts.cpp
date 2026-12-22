#include "experts.hpp"
#include "qwada/models/qwen4exp/prefill/prefill.hpp"
#include "qwada/models/qwen4exp/prefill/kernels.hpp"
#include "qwada/models/qwen4exp/decode/mtp.hpp"
#include "qwada/core/progress.hpp"
#include "qwada/kernels/cpu/expert_layout.hpp"
#include "qwada/models/qwen4exp/geometry.hpp"
#include "qwada/kernels/cpu/pool.hpp"
#include "qwada/core/peer_experts.hpp"
#include "qwada/log.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>
#include <vector>
#include <future>

namespace qwada::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::Group::cpu_prepare() {
    const size_t want = (size_t) T * N;
    if (m.cpu_x_n < want) {
        if (m.cpu_x) cudaFreeHost(m.cpu_x);
        m.cpu_x = nullptr;
        m.cpu_x_n = 0;
        const unsigned flags = grp_mapped && models::qwen4exp::shape_is_flash() ? cudaHostAllocMapped : cudaHostAllocDefault;
        if (cudaHostAlloc((void**) &m.cpu_x, want * sizeof(float), flags) != cudaSuccess) {
            err = "prefill: cannot allocate the CPU experts' activations";
            return false;
        }
        m.cpu_x_n = want;
    }
    if (m.cpu_s == nullptr) {
        cudaStreamCreateWithFlags(&m.cpu_s, cudaStreamNonBlocking);
        cudaEventCreateWithFlags(&m.cpu_ev_x, cudaEventDisableTiming);
    }
    // A selective download needs the source rows built by group() after this call.
    if (grp_mapped && K >= 2 && models::qwen4exp::shape_is_flash() && T >= 768 && rows_cpu < T &&
        core::exp_flag("prefill_cpu_gather", 1) == 1) {
        if (cudaHostGetDevicePointer((void**) &cpu_dst, m.cpu_x, 0) == cudaSuccess) return true;
        cudaGetLastError();
        cpu_dst = nullptr;
    }
    // The host already waited for the picks, which follow the activation writes.
    if (cudaMemcpyAsync(m.cpu_x, m.mixed, want * sizeof(float), cudaMemcpyDeviceToHost, m.cpu_s) != cudaSuccess ||
        cudaEventRecord(m.cpu_ev_x, m.cpu_s) != cudaSuccess) {
        err = "prefill: CPU activation transfer failed";
        return false;
    }
    return true;
}

void Prefill::Run::Chunk::Experts::Group::cpu_select() {
    if (cpu_maybe) {
        // Experts outside the VRAM cache with a host copy and few rows go to the CPU, fewest rows first, up to the
        // share at which the CPU and the GPU's streaming end together.  "Outside" is the cache's own table, not
        // the residency of this read: the slots a read lends, and which lent experts keep a RAM copy, follow its
        // loan (its chunk, the K/V mode's staging), and the CPU rounds an expert differently from the GPU.
        std::vector<std::pair<int32_t, int32_t>> cand;   // (rows, expert)
        for (int32_t e = 0; e < m.g->n_expert; ++e) {
            const int32_t c = m.cnt[(size_t) e];
            if (c == 0 || (m.cache && m.cache->slot_of(l, e) >= 0) || (!on_peer.empty() && on_peer[(size_t) e]) ||
                (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(l, e)))
                continue;
            ++n_stream;
            // A promotion into a GPU-only slot loses its host copy in compact mode. A permanent
            // copy must not move that expert to the CPU and change how its rows are rounded.
            if (m.cpu_excluded_slots && m.host_res) {
                const int32_t slot = m.host_res[(size_t) l * m.g->n_expert + e];
                if (slot >= 0 && slot < m.cpu_excluded_slots) continue;
            }
            int fd = -1;
            uint64_t fo = 0;
            if (c <= qwada::kernels::cpu::MAXT && (m.src->pinned(l, e) || !m.src->file_extent(l, e, fd, fo)))
                cand.emplace_back(c, e);
        }
        std::sort(cand.begin(), cand.end());
        const size_t take = std::min(cand.size(), (size_t) std::llround(m.cpu_share_now * (double) n_stream));
        if (take > 0) {
            on_cpu.assign((size_t) m.g->n_expert, 0);
            for (size_t i = 0; i < take; ++i) {
                on_cpu[(size_t) cand[i].second] = 1;
                rows_cpu += cand[i].first;
            }
            n_cpu = (int64_t) take;
            rows_local -= rows_cpu;
        }
    }
}

bool Prefill::Run::Chunk::Experts::Group::cpu_start() {
    // unweighted rows land in Dm's row order, so the combine weights them like any other row
    if (rows_cpu > 0) {
        const size_t want = (size_t) rows_cpu * N;
        if (m.cpu_rows_n < want) {
            if (m.cpu_rows) cudaFreeHost(m.cpu_rows);
            m.cpu_rows = nullptr;
            m.cpu_rows_n = 0;
            const size_t cap = want * 2;   // headroom: few reallocations
            if (cudaHostAlloc((void**) &m.cpu_rows, cap * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                err = "prefill: cannot allocate the CPU experts' rows";
                return false;
            }
            m.cpu_rows_n = cap;
        }
        const int64_t r0c = T * K - rows_cpu;
        int64_t cpu_tokens = T;
        if (cpu_dst) {
            // The routing IDs are dead. Reuse their mapped space for both directions of the row map.
            cpu_tokens = compact_cpu_rows(src_h + r0c, rows_cpu, T, ids_h, ids_h + T);
            // Copy the FP32 bits as pairs of 16-bit words, with no conversion.
            gather_rows16(reinterpret_cast<const uint16_t*>(m.mixed), m.grp_dev + T, cpu_dst, cpu_tokens, 2 * N, m.cpu_s);
            if (cudaEventRecord(m.cpu_ev_x, m.cpu_s) != cudaSuccess) {
                err = "prefill: cannot record the CPU activation transfer";
                return false;
            }
        }
        const qwada::kernels::cpu::NativeFmt& cf = lay.fmt[(size_t) l];
        namespace kc = qwada::kernels::cpu;
        const bool q2 = kc::q2_native_kernels(cf.gu_type);
        if (q2 && m.cpu_actq.size() < (size_t) T) m.cpu_actq.resize((size_t) T);
        if (!q2 && m.cpu_nact.size() < (size_t) T * kc::kNativeActBytes) m.cpu_nact.resize((size_t) T * kc::kNativeActBytes);
        // the jobs are built here: the source's blob() is not for two threads at once
        m.cpu_need.assign((size_t) cpu_tokens, 0);
        m.cpu_jobs.clear();
        for (int32_t e = 0; e < m.g->n_expert; ++e) {
            if (!on_cpu[(size_t) e]) continue;
            kc::ExpertJobMulti j;
            j.blob = m.src->blob(l, e);
            if (j.blob == nullptr) { err = "prefill: expert source has no blob"; return false; }
            j.nt = m.cnt[(size_t) e];
            for (int r = 0; r < j.nt; ++r) {
                const int64_t pr = (int64_t) m.off[(size_t) e] + r;
                const int32_t src = src_h[(size_t) pr];
                const int32_t tk = cpu_dst ? ids_h[src] : src;
                m.cpu_need[(size_t) tk] = 1;
                if (q2) j.act[r] = &m.cpu_actq[(size_t) tk];
                else j.nact[r] = m.cpu_nact.data() + (size_t) tk * kc::kNativeActBytes;
                j.out[r] = m.cpu_rows + (size_t) (pr - r0c) * N;
            }
            m.cpu_jobs.push_back(j);
        }
        const bool allow_whole = models::qwen4exp::shape_is_flash();
        cpu_fut = std::async(std::launch::async, [&m = m, &cf, &cpu_ms = cpu_ms, q2, cpu_tokens, &owner = owner, allow_whole]() -> bool {
            const auto t0 = Clock::now();
            if (cudaEventSynchronize(m.cpu_ev_x) != cudaSuccess) return false;
            for (int64_t t = 0; t < cpu_tokens; ++t) {
                if (!m.cpu_need[(size_t) t]) continue;
                if (q2) kc::act_quant_any(m.cpu_x + (size_t) t * N, (int) N, m.cpu_actq[(size_t) t]);
                else kc::native_quant_act(cf, m.cpu_x + (size_t) t * N, m.cpu_nact.data() + (size_t) t * kc::kNativeActBytes);
            }
            owner.cpu_pool_->run_split_multi_native(cf, m.cpu_jobs.data(), (int) m.cpu_jobs.size(), allow_whole);
            cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return true;
        });
    }
    return true;
}

}  // namespace qwada::prefill
