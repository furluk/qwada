// src/kernels/cuda/expert_plan.cu - see include/qwada/kernels/expert_plan.hpp. Adapted from Basalt.
#include "qwada/kernels/expert_plan.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace qwada::kernels {
namespace {

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// The entries of the pairs sid[0..n) whose expert has a blob: pair i takes first[x] plus the pairs before it on the same
// expert x (dst = i, tok = i / k). NT pairs at a time (NT the block's threads): a warp finds its pairs on one expert with
// __match_any_sync and adds the counts of the warps before it (wcnt [NT / 32][n_expert], zero on entry and on return);
// first[] advances past each chunk.
template <int NT>
__device__ __forceinline__ void plan_entries(const int32_t* sid, int n, int k, int n_expert, const unsigned long long* blob,
                                             int32_t* first, int32_t* wcnt, int32_t* __restrict__ dst, int32_t* __restrict__ tok) {
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    for (int base = 0; base < n; base += NT) {
        const int i = base + tid;
        int x = i < n ? sid[i] : -1;
        if (x >= 0 && !blob[x]) x = -1;
        const unsigned m = __match_any_sync(0xffffffffu, x);
        const int lower = __popc(m & ((1u << lane) - 1u));
        if (x >= 0 && lower == 0) wcnt[w * n_expert + x] = __popc(m);
        __syncthreads();
        if (x >= 0) {
            int p = first[x] + lower;
            for (int v = 0; v < w; ++v) p += wcnt[v * n_expert + x];
            dst[p] = i;
            tok[p] = i / k;
        }
        __syncthreads();
        for (int e = tid; e < n_expert; e += NT) {
            int t = 0;
            for (int v = 0; v < NT / 32; ++v) {
                t += wcnt[v * n_expert + e];
                wcnt[v * n_expert + e] = 0;
            }
            first[e] += t;
        }
        __syncthreads();
    }
}

// One block of NT threads (256, or 512 for more experts), a thread an expert: the (row, slot) pairs counted by expert (the
// experts on the card); every
// warp scans its experts' counts at once and adds the warps' before it, giving each used expert its group and first entry;
// each pair then takes its place in its group after the pairs before it that chose the same expert (plan_entries).
template <int kPlanThreads>
__global__ void __launch_bounds__(kPlanThreads) moe_plan_kernel(const int32_t* __restrict__ ids, int n, int n_expert,
                                                                 const unsigned long long* __restrict__ blobs, unsigned long long* __restrict__ ptr,
                                                                 int32_t* __restrict__ start, int32_t* __restrict__ n_groups,
                                                                 int32_t* __restrict__ dst, int32_t* __restrict__ tok, int k, int parts) {
    extern __shared__ unsigned long long smb[];
    unsigned long long* blob = smb;                                // [n_expert]
    int32_t* count = reinterpret_cast<int32_t*>(smb + n_expert);   // [n_expert]
    int32_t* first = count + n_expert;                             // [n_expert]: the expert's first entry
    int32_t* wcnt = first + n_expert;                              // [kPlanThreads / 32][n_expert]: plan_entries' counts
    int32_t* sid = wcnt + kPlanThreads / 32 * n_expert;            // [n]: the pairs' experts
    __shared__ int wsum[kPlanThreads / 32][2];                     // each warp's entries and groups
    const int e = threadIdx.x, w = e >> 5, lane = e & 31;
    if (e < n_expert) {
        blob[e] = blobs[e];
        count[e] = 0;
    }
    for (int j = e; j < kPlanThreads / 32 * n_expert; j += kPlanThreads) wcnt[j] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int x = ids[i];
        sid[i] = x;
        if (blob[x]) atomicAdd(&count[x], 1);
    }
    __syncthreads();
    const int c = e < n_expert ? count[e] : 0;
    int s = c, used = c > 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, s, o), u = __shfl_up_sync(0xffffffffu, used, o);
        if (lane >= o) {
            s += t;
            used += u;
        }
    }
    if (lane == 31) {
        wsum[w][0] = s;
        wsum[w][1] = used;
    }
    __syncthreads();
    int at = 0, g = 0;
    for (int j = 0; j < w; ++j) {
        at += wsum[j][0];
        g += wsum[j][1];
    }
    if (e < n_expert) first[e] = at + s - c;
    if (c > 0) {
        ptr[g + used - 1] = blob[e];
        if (parts > 1) ptr[n + g + used - 1] = blobs[n_expert + e];
        start[g + used - 1] = at + s - c;
    }
    if (e == kPlanThreads - 1) {   // the totals
        start[g + used] = at + s;
        start[g + used + 1] = at + s;
        *n_groups = g + used;
    }
    __syncthreads();
    plan_entries<kPlanThreads>(sid, n, k, n_expert, blob, first, wcnt, dst, tok);
}

}  // namespace

void moe_plan(const int32_t* ids, int rows, int k, int n_expert, const unsigned long long* blobs, unsigned long long* ptr,
              int32_t* start, int32_t* n_groups, int32_t* dst, int32_t* tok, void* stream, int parts) {
    const int n = rows * k;
    if (n <= 0) return;
    if (n > kPlanMaxPairs) throw std::invalid_argument("moe_plan: more pairs than kPlanMaxPairs");
    if (n_expert > 512) throw std::invalid_argument("moe_plan: more than 512 experts");
    const auto go = [&](auto kernel, int nt) {
        const size_t smem = (size_t) n_expert * (sizeof(unsigned long long) + (2 + nt / 32) * sizeof(int32_t)) + (size_t) n * sizeof(int32_t);
        kernel<<<1, nt, smem, (cudaStream_t) stream>>>(ids, n, n_expert, blobs, ptr, start, n_groups, dst, tok, k, parts);
    };
    if (n_expert <= 256) go(moe_plan_kernel<256>, 256);
    else go(moe_plan_kernel<512>, 512);
    check("moe_plan");
}

}  // namespace qwada::kernels
