// src/models/qwen4exp/kernels/resident_plan.cuh - the device-built plan of a window's routed entries when every
// routed expert is resident (resident_plan in verify_kernels.hpp), as one CTA's body: resident_plan_kernel runs it
// alone, the fused hyper-connection read's top-k item right after it writes the ids.
#pragma once

#include <cstdint>

#include "qwada/models/qwen4exp/kernels/verify_kernels.hpp"

namespace qwada::kernels {

struct ResidentPlanSmem {
    int32_t ids[kResidentPlanMax];
    unsigned long long ptr[kResidentPlanMax];
    int32_t first[kResidentPlanMax];
    int32_t cnt[kResidentPlanMax];
    int32_t gstart[kResidentPlanMax];
    int bad;
};

/// The plan of entries ids[0, n) (n <= kResidentPlanMax, k per token) into pl: every thread of the CTA calls it, with
/// at least n threads.  The ids are read through L2, so the CTA that wrote them may plan them after a barrier.
__device__ __forceinline__ void resident_plan_body(ResidentPlanSmem& sm, int tid, const int32_t* ids, int n, int k,
                                                   const int32_t* __restrict__ res, int n_expert,
                                                   const uint8_t* cache_base, const unsigned long long* slot_off,
                                                   long long blob, int32_t* __restrict__ pl, long long capx,
                                                   uint32_t* skip, uint32_t ring, volatile uint32_t* plan_err) {
    if (tid == 0) sm.bad = 0;
    __syncthreads();

    int32_t eid = -1;
    if (tid < n) {
        eid = __ldcg(ids + tid);
        sm.ids[tid] = eid;
        const int32_t slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        if (slot < 0) {
            atomicOr(&sm.bad, 1);
        } else {
            sm.ptr[tid] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        }
    }
    __syncthreads();
    if (sm.bad) {
        if (tid == 0 && skip != nullptr) *skip = 0;
        if (tid == 0 && skip == nullptr) {   // no host plan to fall back on: an empty plan, and the host is told
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    if (tid < n) {
        for (int j = 0; j < n; ++j) {
            if (sm.ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
        const bool is_first = (first_j == tid);
        sm.first[tid] = is_first ? 1 : 0;
        sm.cnt[tid] = is_first ? count_same : 0;
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (tid < n && first_j == tid) {
        int grp_idx = 0;
        int ent_start = 0;
        for (int j = 0; j < tid; ++j) {
            grp_idx += sm.first[j];
            ent_start += sm.cnt[j];
        }
        ptr[grp_idx] = sm.ptr[tid];
        start[grp_idx] = ent_start;
        sm.gstart[tid] = ent_start;
    }
    __syncthreads();

    if (tid < n) {
        const int out_idx = sm.gstart[first_j] + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        int groups = 0;
        for (int j = 0; j < n; ++j) groups += sm.first[j];
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
        if (skip != nullptr) {
            __threadfence();
            *skip = ring;
        }
    }
}

}  // namespace qwada::kernels
