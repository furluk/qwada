// src/models/mistral5/kernels/moe_ring.cu - the experts off the card: the ring that hands a window's rows to the host and the
// merge that takes the host's rows back (qwada/models/mistral5/kernels.hpp). Adapted from Basalt.
#include "qwada/models/mistral5/kernels.hpp"

#include "launch.cuh"

namespace qwada::models::mistral5 {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ uint32_t load(const uint32_t* word) { return *const_cast<const volatile uint32_t*>(word); }

__global__ void __launch_bounds__(kThreads) moe_ring_kernel(const int32_t* __restrict__ ids, int rows, int k,
                                                            const unsigned long long* __restrict__ tab,
                                                            const float* __restrict__ x, int width, int layer, float* x_m,
                                                            int32_t* ids_m, MoeBell* bell, uint32_t* seq) {
    __shared__ uint32_t off_rows, stopped;
    const int n = rows * k;
    if (threadIdx.x == 0) off_rows = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += kThreads)
        if (!tab[ids[i]]) atomicOr(&off_rows, 1u << (i / k));
    __syncthreads();
    const uint32_t off = off_rows;
    if (!off) return;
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

// Block p: a pair off the card takes row p of the host's rows once its ticket is done; the card's pairs stay.
__global__ void __launch_bounds__(kThreads) moe_merge_kernel(const int32_t* __restrict__ ids,
                                                             const unsigned long long* __restrict__ tab,
                                                             const float* host_rows, float* __restrict__ out, int width,
                                                             const MoeBell* bell, const uint32_t* seq, bool wait) {
    const int p = blockIdx.x;
    if (tab[ids[p]]) return;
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

}  // namespace

void moe_ring(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* x, int width, int layer,
              float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream) {
    if (rows <= 0) return;
    if (rows > kRows || k > 16 || layer < 0 || layer > 0xff) throw std::runtime_error("mistral5 moe_ring: rows, pairs or layer");
    launch(moe_ring_kernel, dim3(1), dim3(kThreads), 0, (cudaStream_t) stream, ids, rows, k, tab, x, width, layer, x_m, ids_m,
           bell, seq);
    check("moe_ring");
}

void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows, float* out,
               int width, const MoeBell* bell, const uint32_t* seq, bool wait, void* stream) {
    if (rows <= 0) return;
    launch(moe_merge_kernel, dim3((unsigned) (rows * k)), dim3(kThreads), 0, (cudaStream_t) stream, ids, tab, host_rows, out,
           width, bell, seq, wait);
    check("moe_merge");
}

void moe_scatter(const float* rows, const int32_t* pair, int n, int width, float* out, void* stream) {
    if (n <= 0) return;
    if (width % 4) throw std::runtime_error("mistral5 moe_scatter: a multiple of 4 values");
    scatter_kernel<<<(unsigned) n, 64, 0, (cudaStream_t) stream>>>(rows, pair, width, out);
    check("moe_scatter");
}

}  // namespace qwada::models::mistral5
