// src/models/mistral5/kernels/vision_attention.cu - the image encoder's attention in one launch: the scores never leave the block.
#include "kernels/cuda/mx_mma.cuh"
#include "launch.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>

namespace qwada::models::mistral5 {
namespace {
namespace mx = qwada::kernels::mxmma;

constexpr int D = kVisionHead, DS = D + 16;                         // DS: a row in shared memory, clear of bank conflicts
constexpr int kWarps = 8, kThreads = kWarps * 32;
constexpr int BQ = kWarps * 16, BK = 64;                            // a block's queries, and the keys of a step
constexpr int kPieces = D / 8, kLoads = BK * kPieces / kThreads;    // a row in 16-byte pieces, and a lane's of a step

constexpr double kLog2E = 1.4426950408889634;

__device__ __forceinline__ uint32_t half2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float exp2_fast(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float warp_max(float v) {   // over a row's four lanes
#pragma unroll
    for (int o = 1; o <= 2; o <<= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float row_sum(float v) {
#pragma unroll
    for (int o = 1; o <= 2; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// One head and BQ queries a block, 16 a warp: each lane two rows (gq and gq + 8 of them) and the columns 2 t, 2 t + 1 of every
// tile of eight. The softmax runs along the keys with the largest score so far taken out; a larger one scales the sums down.
__global__ void __launch_bounds__(kThreads) attention_kernel(const __half* __restrict__ Q, const __half* __restrict__ K,
                                                             const __half* __restrict__ V, __nv_bfloat16* __restrict__ O, int n, int W,
                                                             float scale_log2) {
    __shared__ __align__(16) __half sK[BK][DS], sV[BK][DS];
    const int h = blockIdx.y, q0 = blockIdx.x * BQ, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;
    const __half *Qh = Q + h * D, *Kh = K + h * D, *Vh = V + h * D;
    const uint4 none = make_uint4(0, 0, 0, 0);
    const auto word = [&](int r, int c) { return *reinterpret_cast<const uint32_t*>(&sK[r][c]); };
    uint32_t qa[D / 16][4];
#pragma unroll 1
    for (int half = 0; half < BQ / BK; ++half) {   // the queries reach the registers through the keys' memory
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            const int i = j * kThreads + tid, r = q0 + half * BK + i / kPieces, c = i % kPieces * 8;
            *reinterpret_cast<uint4*>(&sK[i / kPieces][c]) = r < n ? *reinterpret_cast<const uint4*>(Qh + (size_t) r * W + c) : none;
        }
        __syncthreads();
        if (warp / (BK / 16) == half) {
            const int r = warp % (BK / 16) * 16 + gq;
#pragma unroll
            for (int kk = 0; kk < D / 16; ++kk) {
                qa[kk][0] = word(r, kk * 16 + t * 2);
                qa[kk][1] = word(r + 8, kk * 16 + t * 2);
                qa[kk][2] = word(r, kk * 16 + t * 2 + 8);
                qa[kk][3] = word(r + 8, kk * 16 + t * 2 + 8);
            }
        }
        __syncthreads();
    }
    float o[D / 8][4] = {};
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};   // of the two rows: the largest score and the sum of the weights
    for (int k0 = 0; k0 < n; k0 += BK) {
        uint4 keys[kLoads], values[kLoads];   // all loads before the first store
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            const int i = j * kThreads + tid, r = k0 + i / kPieces, c = i % kPieces * 8;
            keys[j] = values[j] = none;
            if (r < n) {
                keys[j] = *reinterpret_cast<const uint4*>(Kh + (size_t) r * W + c);
                values[j] = *reinterpret_cast<const uint4*>(Vh + (size_t) r * W + c);
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            const int i = j * kThreads + tid;
            *reinterpret_cast<uint4*>(&sK[i / kPieces][i % kPieces * 8]) = keys[j];
            *reinterpret_cast<uint4*>(&sV[i / kPieces][i % kPieces * 8]) = values[j];
        }
        __syncthreads();
        float s[BK / 8][4] = {};
#pragma unroll
        for (int kk = 0; kk < D / 16; ++kk)
#pragma unroll
            for (int j = 0; j < BK / 8; ++j)
                mx::mma_f16_k16(s[j], qa[kk], word(j * 8 + gq, kk * 16 + t * 2), word(j * 8 + gq, kk * 16 + t * 2 + 8), s[j]);
        float top[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int j = 0; j < BK / 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                s[j][e] = k0 + j * 8 + t * 2 + (e & 1) < n ? s[j][e] * scale_log2 : -INFINITY;
                top[e >> 1] = fmaxf(top[e >> 1], s[j][e]);
            }
        float less[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            top[i] = fmaxf(m[i], warp_max(top[i]));
            less[i] = exp2_fast(m[i] - top[i]);
            m[i] = top[i];
            l[i] *= less[i];
        }
#pragma unroll
        for (int j = 0; j < BK / 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                s[j][e] = exp2_fast(s[j][e] - m[e >> 1]);
                l[e >> 1] += s[j][e];
            }
#pragma unroll
        for (int d = 0; d < D / 8; ++d)
#pragma unroll
            for (int e = 0; e < 4; ++e) o[d][e] *= less[e >> 1];
#pragma unroll
        for (int kt = 0; kt < BK / 16; ++kt) {
            const float *u = s[2 * kt], *w = s[2 * kt + 1];
            const uint32_t a[4] = {half2(u[0], u[1]), half2(u[2], u[3]), half2(w[0], w[1]), half2(w[2], w[3])};
#pragma unroll
            for (int d = 0; d < D / 8; ++d) {
                uint32_t b0, b1;
                const uint32_t at = (uint32_t) __cvta_generic_to_shared(&sV[kt * 16 + (lane & 15)][d * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(at));
                mx::mma_f16_k16(o[d], a, b0, b1, o[d]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float inv = 1.0f / row_sum(l[i]);
        const int r = q0 + warp * 16 + gq + 8 * i;
        if (r < n)
#pragma unroll
            for (int d = 0; d < D / 8; ++d)
                *reinterpret_cast<__nv_bfloat162*>(&O[(size_t) r * W + h * D + d * 8 + t * 2]) =
                    __floats2bfloat162_rn(o[d][2 * i] * inv, o[d][2 * i + 1] * inv);
    }
}

}  // namespace

void v_attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, int n, int heads, uint16_t* out, void* stream) {
    launch(attention_kernel, dim3((unsigned) ((n + BQ - 1) / BQ), (unsigned) heads), dim3(kThreads), 0, (cudaStream_t) stream,
           reinterpret_cast<const __half*>(q), reinterpret_cast<const __half*>(k), reinterpret_cast<const __half*>(v),
           reinterpret_cast<__nv_bfloat16*>(out), n, heads * D, (float) (kLog2E / std::sqrt((double) D)));
    check("v_attention");
}

}  // namespace qwada::models::mistral5
