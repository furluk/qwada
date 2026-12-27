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

// A logit nobody owns takes no part.
__device__ __forceinline__ bool owned(int i, int base, const int32_t* more) { return i < base || more[i - base] >= 0; }

// A block per (span, row).
__global__ void part_kernel(const float* __restrict__ lo_all, int base, const float* __restrict__ hi_all, const int32_t* __restrict__ more,
                            int n_more, Part* __restrict__ parts) {
    const int n = base + n_more;
    const float* first = lo_all + (size_t) blockIdx.y * base;
    const float* rest = hi_all + (size_t) blockIdx.y * n_more;
    const auto logit = [&](int i) { return i < base ? first[i] : rest[i - base]; };
    __shared__ float best[kThreads];
    __shared__ int id[kThreads];
    const int t = threadIdx.x, lo = blockIdx.x * kSpan, hi = min(lo + kSpan, n);
    float b = -FLT_MAX;
    int bi = 0x7fffffff;
    for (int i = lo + t; i < hi; i += kThreads)
        if (owned(i, base, more) && above(logit(i), i, b, bi)) b = logit(i), bi = i;
    best[t] = b, id[t] = bi;
    __syncthreads();
    for (int w = kThreads / 2; w; w >>= 1) {
        if (t < w && above(best[t + w], id[t + w], best[t], id[t])) best[t] = best[t + w], id[t] = id[t + w];
        __syncthreads();
    }
    b = best[0], bi = id[0];
    __syncthreads();
    float s = 0.f;
    for (int i = lo + t; i < hi; i += kThreads)
        if (owned(i, base, more)) s += expf(logit(i) - b);
    best[t] = s;
    __syncthreads();
    for (int w = kThreads / 2; w; w >>= 1) {
        if (t < w) best[t] += best[t + w];
        __syncthreads();
    }
    if (t == 0) parts[blockIdx.y * gridDim.x + blockIdx.x] = {b, bi, best[0]};
}

__global__ void merge_kernel(const Part* __restrict__ all, int n, int base, const int32_t* __restrict__ more, int32_t* __restrict__ id, float* __restrict__ prob) {
    const int r = blockIdx.x;
    const Part* parts = all + (size_t) r * n;
    Part m = parts[0];
    for (int i = 1; i < n; ++i)
        if (above(parts[i].best, parts[i].id, m.best, m.id)) m.best = parts[i].best, m.id = parts[i].id;
    float s = 0.f;
    for (int i = 0; i < n; ++i) s += parts[i].sum * expf(parts[i].best - m.best);
    id[r] = m.id < base ? m.id : more[m.id - base];
    prob[r] = 1.0f / s;
}

__global__ void rows_kernel(const uint8_t* __restrict__ head, int64_t row_bytes, const int32_t* __restrict__ token,
                            const int32_t* __restrict__ slot, uint8_t* __restrict__ rows, int32_t* __restrict__ ids) {
    const int t = token[blockIdx.x], s = slot[blockIdx.x];
    const uint4* from = reinterpret_cast<const uint4*>(head + (int64_t) t * row_bytes);
    uint4* to = reinterpret_cast<uint4*>(rows + (int64_t) s * row_bytes);
    for (int i = threadIdx.x; i < (int) (row_bytes / 16); i += blockDim.x) to[i] = from[i];
    if (threadIdx.x == 0) ids[s] = t;
}

}  // namespace

size_t draft_pick_scratch_bytes(int logits, int rows) { return (size_t) ((logits + kSpan - 1) / kSpan) * rows * sizeof(Part); }

void draft_pick(const float* lo, int base, const float* hi, const int32_t* more, int n_more, int rows, int32_t* id, float* prob,
                void* scratch, void* stream) {
    if (rows <= 0) return;
    const int blocks = (base + n_more + kSpan - 1) / kSpan;
    Part* parts = static_cast<Part*>(scratch);
    launch(part_kernel, dim3(blocks, rows), dim3(kThreads), 0, (cudaStream_t) stream, lo, base, hi, more, n_more, parts);
    launch(merge_kernel, dim3(rows), dim3(1), 0, (cudaStream_t) stream, (const Part*) parts, blocks, base, more, id, prob);
    check("draft_pick");
}

void head_rows(const uint8_t* head, int64_t row_bytes, const int32_t* token, const int32_t* slot, int n, uint8_t* rows,
               int32_t* ids, void* stream) {
    if (n <= 0) return;
    if (row_bytes % 16) throw std::runtime_error("mistral5 head_rows: a multiple of 16 bytes");
    launch(rows_kernel, dim3(n), dim3(64), 0, (cudaStream_t) stream, head, row_bytes, token, slot, rows, ids);
    check("head_rows");
}

}  // namespace qwada::models::mistral5
