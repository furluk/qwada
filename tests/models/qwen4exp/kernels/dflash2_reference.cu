#include "dflash2_reference.hpp"

#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace qwada::core::dflash2 {
namespace {

using Bf16 = __nv_bfloat16;

__device__ float sum_warp(float x) {
    for (int d = 16; d > 0; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

__global__ void swiglu_kernel(const Bf16* x, Bf16* out, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int offset = (i / width) * (2 * width) + i % width;
    const float gate = x[offset];
    out[i] = __float2bfloat16_rn(gate / (1 + expf(-gate)) * float(x[offset + width]));
}

template <int D, bool Full>
__device__ const Bf16* attention_row(const Bf16* draft, const Bf16* context, int cell, int offset, int head) {
    static_assert((W & (W - 1)) == 0);
    constexpr int KV = kv_heads * D;
    const int pos = Full ? cell + offset : (cell + offset) & (W - 1);
    return offset < 0 ? context + (size_t) pos * KV + head * D : draft + offset * KV + head * D;
}

template <bool FromDevice, int D = dim, bool Full = false>
__global__ void attention_tiles(const Bf16* q, const Bf16* k, const Bf16* v, const Bf16* context_k,
                                const Bf16* context_v, int64_t pos_value, const int64_t* pos_device, float* partial) {
    __shared__ float scores[tile_keys];
    __shared__ float maxima[4], sums[4];
    const int64_t pos = FromDevice ? *pos_device : pos_value;
    const int item = blockIdx.x, row = item / heads, head = item % heads;
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int kh = head / (heads / kv_heads);
    const int cell = (int) (Full ? pos : pos % W);
    const int first = Full ? -(int) pos : -(int) min(pos, int64_t{D == dim ? W - 1 : W});
    const int start = first + (int) blockIdx.y * tile_keys;
    const int left = Full ? first : max(first, row - W + (D == dim ? 1 : 0));
    const int right = D == dim ? row : B - 1;
    float* out = partial + (item * gridDim.y + blockIdx.y) * (D + 2);
    if (start > right) {
        if constexpr (D == dim) {
            out[t] = 0;
            if (!t) { out[D] = -CUDART_INF_F; out[D + 1] = 0; }
        }
        return;
    }
    const Bf16* query = q + item * D;
    float query_values[D / 32];
#pragma unroll
    for (int i = 0; i < D / 32; ++i) query_values[i] = float(query[lane + i * 32]);
    for (int j = warp; j < tile_keys; j += 4) {
        const int offset = start + j;
        const bool visible = offset >= left && offset <= right;
        float dot = 0;
        if (visible) {
            const Bf16* key = attention_row<D, Full>(k, context_k, cell, offset, kh);
#pragma unroll
            for (int i = 0; i < D / 32; ++i) dot = fmaf(query_values[i], float(key[lane + i * 32]), dot);
        }
        dot = sum_warp(dot);
        if (!lane) scores[j] = visible ? dot * (D == dim ? 0.08838834765f : 0.0625f) : -CUDART_INF_F;
    }
    __syncthreads();
    float mx = scores[t];
    for (int d = 16; d > 0; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d));
    if (!lane) maxima[warp] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
    const float p = mx == -CUDART_INF_F ? 0 : expf(scores[t] - mx);
    scores[t] = p;
    const float sum = sum_warp(p);
    if (!lane) sums[warp] = sum;
    __syncthreads();
    for (int col = t; col < D; col += tile_keys) {
        float value = 0;
        for (int j = 0; j < tile_keys && start + j <= right; ++j)
            if (scores[j] != 0) value = fmaf(scores[j], float(attention_row<D, Full>(v, context_v, cell, start + j, kh)[col]), value);
        out[col] = value;
    }
    if (!t) { out[D] = mx; out[D + 1] = sums[0] + sums[1] + sums[2] + sums[3]; }
}

template <int D = dim, bool Full = false>
__global__ void attention_join(const float* partial, Bf16* out, int stride, const int64_t* pos = nullptr) {
    const int item = blockIdx.x, col = threadIdx.x;
    extern __shared__ float weights[];
    __shared__ float denom;
    int splits = stride;
    if constexpr (D != dim) {
        const int prefix = (int) (Full ? *pos : min(*pos, int64_t{W}));
        splits = (prefix + B + tile_keys - 1) / tile_keys;
    }
    const float* base = partial + item * stride * (D + 2);
    if (!col) {
        float mx = -CUDART_INF_F, sum = 0;
        for (int t = 0; t < splits; ++t) mx = fmaxf(mx, base[t * (D + 2) + D]);
        for (int t = 0; t < splits; ++t) {
            weights[t] = expf(base[t * (D + 2) + D] - mx);
            sum += weights[t] * base[t * (D + 2) + D + 1];
        }
        denom = sum;
    }
    __syncthreads();
    float value = 0;
    for (int t = 0; t < splits; ++t) value = fmaf(weights[t], base[t * (D + 2) + col], value);
    out[item * D + col] = __float2bfloat16_rn(value / denom);
}

__global__ void dmtp_add_kernel(Bf16* x, const Bf16* delta) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] = __float2bfloat16_rn(float(x[i]) + float(delta[i]));
}

__global__ void dmtp_widen_clip_kernel(const Bf16* x, float* y, int count, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = fminf(limit, fmaxf(-limit, float(x[i])));
}

__device__ void unpack_bf16(uint4 packed, float* out) {
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i] = __uint_as_float(words[i] << 16);
        out[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
    }
}

// The warp-per-channel projection project replaced: lanes split K in eight-element chunks.
__global__ void project_warp_kernel(const Bf16* __restrict__ w, const Bf16* __restrict__ x, Bf16* __restrict__ y,
                                    int rows, int n, int in) {
    const int first = blockIdx.y * B;
    rows = min(rows - first, B);
    x += (size_t) first * in;
    y += (size_t) first * n;
    const int lane = threadIdx.x & 31;
    const int j = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (j >= n) return;
    float acc[B] = {};
    const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t) j * in);
    const int chunks = in / 8;
    for (int c = lane; c < chunks; c += 32) {
        float wv[8];
        unpack_bf16(wr[c], wv);
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            float xv[8];
            unpack_bf16(reinterpret_cast<const uint4*>(x + (size_t) r * in)[c], xv);
#pragma unroll
            for (int q = 0; q < 8; ++q) acc[r] += wv[q] * xv[q];
        }
    }
    for (int r = 0; r < rows; ++r) {
        const float value = sum_warp(acc[r]);
        if (lane == 0) y[(size_t) r * n + j] = __float2bfloat16_rn(value);
    }
}

const Bf16* bf(const uint16_t* x) { return reinterpret_cast<const Bf16*>(x); }
Bf16* bf(uint16_t* x) { return reinterpret_cast<Bf16*>(x); }
}  // namespace

void swiglu(const uint16_t* x, uint16_t* out, int rows, cudaStream_t s, int width) {
    swiglu_kernel<<<rows * width / 256, 256, 0, s>>>(bf(x), bf(out), width);
}

void attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* ck,
               const uint16_t* cv, int64_t pos, float* tmp, uint16_t* out, cudaStream_t s) {
    const int splits = ((int) std::min<int64_t>(pos, W - 1) + B + tile_keys - 1) / tile_keys;
    attention_tiles<false><<<dim3(B * heads, splits), dim, 0, s>>>(bf(q), bf(k), bf(v), bf(ck), bf(cv), pos, nullptr, tmp);
    attention_join<><<<B * heads, dim, splits * sizeof(float), s>>>(tmp, bf(out), splits);
}

void attention_dev(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* ck,
                   const uint16_t* cv, int rows, const int64_t* pos, float* tmp, uint16_t* out, cudaStream_t s) {
    attention_tiles<true><<<dim3(rows * heads, tiles), dim, 0, s>>>(bf(q), bf(k), bf(v), bf(ck), bf(cv), 0, pos, tmp);
    attention_join<><<<rows * heads, dim, tiles * sizeof(float), s>>>(tmp, bf(out), tiles);
}

void dmtp_attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* ck,
                    const uint16_t* cv, const int64_t* pos, int capacity, bool full, float* tmp,
                    uint16_t* out, cudaStream_t s) {
    const int splits = ((full ? capacity : W) + B + tile_keys - 1) / tile_keys;
    if (full) {
        attention_tiles<true, dmtp_dim, true><<<dim3(B * heads, splits), tile_keys, 0, s>>>(bf(q), bf(k), bf(v), bf(ck), bf(cv), 0, pos, tmp);
        attention_join<dmtp_dim, true><<<B * heads, dmtp_dim, splits * sizeof(float), s>>>(tmp, bf(out), splits, pos);
    } else {
        attention_tiles<true, dmtp_dim, false><<<dim3(B * heads, splits), tile_keys, 0, s>>>(bf(q), bf(k), bf(v), bf(ck), bf(cv), 0, pos, tmp);
        attention_join<dmtp_dim, false><<<B * heads, dmtp_dim, splits * sizeof(float), s>>>(tmp, bf(out), splits, pos);
    }
}

void project_warp(const uint16_t* w, const uint16_t* x, uint16_t* y, int rows, int n, int in, cudaStream_t s) {
    project_warp_kernel<<<dim3((n + 7) / 8, (rows + B - 1) / B), 256, 0, s>>>(bf(w), bf(x), bf(y), rows, n, in);
}

void dmtp_add_condition(uint16_t* embedding, const uint16_t* delta, cudaStream_t s) {
    dmtp_add_kernel<<<H / 256, 256, 0, s>>>(bf(embedding), bf(delta));
}

void dmtp_widen_clip(const uint16_t* x, float* y, int count, float limit, cudaStream_t s) {
    dmtp_widen_clip_kernel<<<(count + 255) / 256, 256, 0, s>>>(bf(x), y, count, limit);
}

}  // namespace qwada::core::dflash2
