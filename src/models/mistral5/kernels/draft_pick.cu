// src/models/mistral5/kernels/draft_pick.cu - the drafter's greedy pick and its probability over a row of logits.
#include "qwada/models/mistral5/kernels.hpp"

#include "models/mistral5/kernels/launch.cuh"

#include <cfloat>

namespace qwada::models::mistral5 {
namespace {

constexpr int kThreads = 256;
constexpr int kSpan = 4096;   // logits a block of the first launch takes

struct Part {
    float best;
    int32_t id;
    float sum;   // of exp(logit - best) over the span
};

__device__ __forceinline__ bool above(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

__global__ void part_kernel(const float* __restrict__ logits, int n, Part* __restrict__ parts) {
    __shared__ float best[kThreads];
    __shared__ int id[kThreads];
    const int t = threadIdx.x, lo = blockIdx.x * kSpan, hi = min(lo + kSpan, n);
    float b = -FLT_MAX;
    int bi = 0x7fffffff;
    for (int i = lo + t; i < hi; i += kThreads)
        if (above(logits[i], i, b, bi)) b = logits[i], bi = i;
    best[t] = b, id[t] = bi;
    __syncthreads();
    for (int w = kThreads / 2; w; w >>= 1) {
        if (t < w && above(best[t + w], id[t + w], best[t], id[t])) best[t] = best[t + w], id[t] = id[t + w];
        __syncthreads();
    }
    b = best[0], bi = id[0];
    __syncthreads();
    float s = 0.f;
    for (int i = lo + t; i < hi; i += kThreads) s += expf(logits[i] - b);
    best[t] = s;
    __syncthreads();
    for (int w = kThreads / 2; w; w >>= 1) {
        if (t < w) best[t] += best[t + w];
        __syncthreads();
    }
    if (t == 0) parts[blockIdx.x] = {b, bi, best[0]};
}

__global__ void merge_kernel(const Part* __restrict__ parts, int n, int32_t* __restrict__ id, float* __restrict__ prob) {
    Part m = parts[0];
    for (int i = 1; i < n; ++i)
        if (above(parts[i].best, parts[i].id, m.best, m.id)) m.best = parts[i].best, m.id = parts[i].id;
    float s = 0.f;
    for (int i = 0; i < n; ++i) s += parts[i].sum * expf(parts[i].best - m.best);
    *id = m.id;
    *prob = 1.0f / s;
}

}  // namespace

size_t draft_pick_scratch_bytes(int n_vocab) { return (size_t) ((n_vocab + kSpan - 1) / kSpan) * sizeof(Part); }

void draft_pick(const float* logits, int n_vocab, int32_t* id, float* prob, void* scratch, void* stream) {
    const int blocks = (n_vocab + kSpan - 1) / kSpan;
    Part* parts = static_cast<Part*>(scratch);
    launch(part_kernel, dim3(blocks), dim3(kThreads), 0, (cudaStream_t) stream, logits, n_vocab, parts);
    launch(merge_kernel, dim3(1), dim3(1), 0, (cudaStream_t) stream, (const Part*) parts, blocks, id, prob);
    check("draft_pick");
}

}  // namespace qwada::models::mistral5
