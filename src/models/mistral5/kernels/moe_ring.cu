// src/models/mistral5/kernels/moe_ring.cu - the experts off the card: the ring that hands a window's rows to the host and the
// merge that takes the host's rows back (qwada/models/mistral5/kernels.hpp). Adapted from Basalt.
#include "qwada/models/mistral5/kernels.hpp"

#include "launch.cuh"

namespace qwada::models::mistral5 {
namespace {

constexpr int kThreads = 256;
constexpr unsigned kHiddenBlocks = 16;

__device__ __forceinline__ uint32_t load(const uint32_t* word) { return *const_cast<const volatile uint32_t*>(word); }

__global__ void __launch_bounds__(kThreads) moe_ring_kernel(const int32_t* __restrict__ ids, int rows, int k, int n_expert,
                                                            const unsigned long long* __restrict__ tab,
                                                            const float* __restrict__ x, int width, int layer, float* x_m,
                                                            int32_t* ids_m, MoeBell* bell, uint32_t* seq) {
    __shared__ uint32_t off_rows, any, stopped;
    const int n = rows * k;
    if (threadIdx.x == 0) off_rows = any = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += kThreads)
        if (!tab[n_expert + ids[i]]) {
            any = 1;
            if (!tab[ids[i]]) atomicOr(&off_rows, 1u << (i / k));
        }
    __syncthreads();
    const uint32_t off = off_rows;
    if (!any) return;
    uint32_t ticket = 0;
    if (threadIdx.x == 0) {
        ticket = *seq + 1;
        if (!ticket) ticket = 1;
        *seq = ticket;
        stopped = load(&bell->abort);
    }
    __syncthreads();
    if (stopped) return;
    for (int i = threadIdx.x; i < n; i += kThreads) ids_m[i] = ids[i];
    for (int r = 0; r < rows; ++r)
        if (off >> r & 1)
            for (int c = threadIdx.x; c < width; c += kThreads) x_m[(size_t) r * width + c] = x[(size_t) r * width + c];
    if (threadIdx.x == 0) *(volatile uint32_t*) &bell->ticket = ticket;
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile uint32_t*) &bell->ring = 1u | (uint32_t) layer << 8 | (uint32_t) rows << 16;
        __threadfence_system();
    }
}

// A block takes every gridDim.x-th group; the last block done rings.
__global__ void __launch_bounds__(kThreads) moe_hidden_kernel(const unsigned long long* __restrict__ down,
                                                              const int32_t* __restrict__ start, const int32_t* __restrict__ n_groups,
                                                              const int32_t* __restrict__ dst, const uint16_t* __restrict__ hidden,
                                                              int blocks, uint8_t* hidden_m, MoeBell* bell, const uint32_t* seq,
                                                              uint32_t* count) {
    constexpr int kFrom = 18, kTo = 17;   // 16-bit words of a q8_1 block {scale, sum, codes} and of a Q8_0 block {scale, codes}
    extern __shared__ __align__(16) uint16_t row[];
    const int n = blocks * kTo;
    for (int g = blockIdx.x; g < *n_groups; g += gridDim.x) {
        if (down[g]) continue;
        for (int e = start[g]; e < start[g + 1]; ++e) {
            const uint16_t* h = hidden + (size_t) e * blocks * kFrom;
            for (int i = threadIdx.x; i < n; i += kThreads) row[i] = h[i / kTo * kFrom + (i % kTo ? i % kTo + 1 : 0)];
            __syncthreads();
            uint4* to = reinterpret_cast<uint4*>(hidden_m + (size_t) dst[e] * n * 2);
            for (int i = threadIdx.x; i < n / 8; i += kThreads) to[i] = reinterpret_cast<const uint4*>(row)[i];
            __syncthreads();
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(count, 1u) == gridDim.x - 1) {
        *count = 0;
        __threadfence_system();
        *(volatile uint32_t*) &bell->hidden = *seq;
        __threadfence_system();
    }
}

// Block p: a pair without down rows on the card takes row p of the host's rows once its ticket is done; the others stay.
__global__ void __launch_bounds__(kThreads) moe_merge_kernel(const int32_t* __restrict__ ids,
                                                             const unsigned long long* __restrict__ down,
                                                             const float* host_rows, float* __restrict__ out, int width,
                                                             const MoeBell* bell, const uint32_t* seq, bool wait) {
    const int p = blockIdx.x;
    if (down[ids[p]]) return;
    float* o = out + (size_t) p * width;
    if (!wait) {
        for (int c = threadIdx.x; c < width; c += kThreads) o[c] = 0.0f;
        return;
    }
    __shared__ uint32_t taken;
    if (threadIdx.x == 0) {
        const uint32_t want = *seq;
        uint32_t spins = 0;
        taken = 1;
        while (load(&bell->done) != want) {
            if ((++spins & 15u) == 0 && load(&bell->abort)) {
                taken = 0;
                break;
            }
            __nanosleep(200);
        }
        __threadfence_system();
    }
    __syncthreads();
    if (!taken) return;
    for (int c = threadIdx.x; c < width; c += kThreads) o[c] = __ldcv(host_rows + (size_t) p * width + c);
}

__global__ void scatter_kernel(const float* __restrict__ rows, const int32_t* __restrict__ pair, int width, float* __restrict__ out) {
    const float4* from = reinterpret_cast<const float4*>(rows + (size_t) blockIdx.x * width);
    float4* to = reinterpret_cast<float4*>(out + (size_t) pair[blockIdx.x] * width);
    for (int i = threadIdx.x; i < width / 4; i += blockDim.x) to[i] = from[i];
}

__global__ void mapped_copy_kernel(const uint4* __restrict__ from, uint4* __restrict__ to, uint32_t n) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) to[i] = from[i];
}

}  // namespace

void moe_ring(const int32_t* ids, int rows, int k, int n_expert, const unsigned long long* tab, const float* x, int width, int layer,
              float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream) {
    if (rows <= 0) return;
    if (rows > kRows || k > 16 || layer < 0 || layer > 0xff) throw std::runtime_error("mistral5 moe_ring: rows, pairs or layer");
    launch(moe_ring_kernel, dim3(1), dim3(kThreads), 0, (cudaStream_t) stream, ids, rows, k, n_expert, tab, x, width, layer, x_m, ids_m,
           bell, seq);
    check("moe_ring");
}

void moe_hidden(const unsigned long long* down, const int32_t* start, const int32_t* n_groups, const int32_t* dst, const void* hidden,
                int width, uint8_t* hidden_m, MoeBell* bell, const uint32_t* seq, uint32_t* count, void* stream) {
    if (width % 256 || width > 8192) throw std::runtime_error("mistral5 moe_hidden: the rows' width");
    launch(moe_hidden_kernel, dim3(kHiddenBlocks), dim3(kThreads), moe_hidden_row_bytes(width), (cudaStream_t) stream, down, start,
           n_groups, dst, static_cast<const uint16_t*>(hidden), width / 32, hidden_m, bell, seq, count);
    check("moe_hidden");
}

void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* down, const float* host_rows, float* out,
               int width, const MoeBell* bell, const uint32_t* seq, bool wait, void* stream) {
    if (rows <= 0) return;
    launch(moe_merge_kernel, dim3((unsigned) (rows * k)), dim3(kThreads), 0, (cudaStream_t) stream, ids, down, host_rows, out,
           width, bell, seq, wait);
    check("moe_merge");
}

void moe_scatter(const float* rows, const int32_t* pair, int n, int width, float* out, void* stream) {
    if (n <= 0) return;
    if (width % 4) throw std::runtime_error("mistral5 moe_scatter: a multiple of 4 values");
    scatter_kernel<<<(unsigned) n, 64, 0, (cudaStream_t) stream>>>(rows, pair, width, out);
    check("moe_scatter");
}

void mapped_copy(const void* from, void* to, size_t bytes, void* stream) {
    if (bytes == 0) return;
    if (((uintptr_t) from | (uintptr_t) to) & 15) throw std::runtime_error("mistral5 mapped_copy: the alignment");
    const uint32_t n = (uint32_t) ((bytes + 15) / 16), blocks = std::min((n + 255) / 256, 256u);
    mapped_copy_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(static_cast<const uint4*>(from), static_cast<uint4*>(to), n);
    check("mapped_copy");
}

}  // namespace qwada::models::mistral5
