#include "dflash2_kernels.hpp"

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

__global__ void capture_kernel(const float* x, Bf16* out, int count, int slot) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count * H) out[(i / H * taps + slot) * H + i % H] = __float2bfloat16_rn(x[i]);
}

__global__ void widen_kernel(const Bf16* x, float* out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = float(x[i]);
}

__global__ void norm_kernel(const Bf16* x, const Bf16* weight, Bf16* out) {
    __shared__ float sums[8];
    const int row = blockIdx.x, t = threadIdx.x;
    x += row * H;
    out += row * H;
    float sum = 0;
    for (int col = t; col < H; col += 256) {
        const float v = x[col];
        sum += v * v;
    }
    sum = sum_warp(sum);
    if ((t % 32) == 0) sums[t / 32] = sum;
    __syncthreads();
    sum = 0;
    for (int w = 0; w < 8; ++w) sum += sums[w];
    const float inv = rsqrtf(sum / H + 1e-6f);
    for (int col = t; col < H; col += 256)
        out[col] = __float2bfloat16_rn(float(x[col]) * inv * float(weight[col]));
}

template <bool Post>
__global__ void conv_kernel(const Bf16* x, const Bf16* delta, const Bf16* base, Bf16* out, Bf16* residual) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = i / H, col = i % H;
    const int group = col / 16;
    const Bf16* coef = delta + row * conv_coeffs + (Post ? 2 * conv_groups : 0) + group;
    const Bf16* filter = base + (Post ? 2 * H : 0) + col;
    float value = (float(filter[0]) + float(coef[0])) * float(x[i]);
    if (row > 0) value = fmaf(float(filter[H]) + float(coef[conv_groups]), float(x[i - H]), value);
    const Bf16 rounded = __float2bfloat16_rn(value);
    if constexpr (Post) residual[i] = __float2bfloat16_rn(float(residual[i]) + float(rounded));
    else out[i] = rounded;
}

__global__ void swiglu_kernel(const Bf16* x, Bf16* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int offset = (i / ff) * (2 * ff) + i % ff;
    const float gate = x[offset];
    out[i] = __float2bfloat16_rn(gate / (1 + expf(-gate)) * float(x[offset + ff]));
}

template <bool Context, bool FromDevice>
__global__ void qkv_kernel(const Bf16* x, const Bf16* wq, const Bf16* wk, Bf16* q, Bf16* k,
                          Bf16* v, int64_t pos_value, const int64_t* pos_device) {
    const int64_t pos = FromDevice ? *pos_device : pos_value;
    // One warp handles a head; each lane holds both rotary pairs.
    const int row = blockIdx.x, head = blockIdx.y, lane = threadIdx.x;
    const bool query = !Context && head < heads;
    const int hi = query ? head : head - (Context ? 0 : heads);
    const Bf16* src = x + row * (Context ? 2 * kv : H + 2 * kv) + head * dim;
    const Bf16* norm_weight = query ? wq : wk;
    float data[4];
    float square = 0;
    for (int i = 0; i < 4; ++i) {
        data[i] = src[lane + i * 32];
        square += data[i] * data[i];
    }
    const float inv = rsqrtf(sum_warp(square) / dim + 1e-6f);
    for (int i = 0; i < 4; ++i)
        data[i] = float(__float2bfloat16_rn(data[i] * inv * float(norm_weight[lane + i * 32])));
    const int64_t position = pos + row;
    const int out_row = Context ? (int) (position % W) : row;
    Bf16* dst = query ? q + row * H + hi * dim : k + out_row * kv + hi * dim;
    for (int i = 0; i < 2; ++i) {
        const int col = lane + i * 32;
        float sin, cos;
        sincosf((float) position * expf(-logf(10000000.0f) * col / (dim / 2)), &sin, &cos);
        dst[col] = __float2bfloat16_rn(data[i] * cos - data[i + 2] * sin);
        dst[col + dim / 2] = __float2bfloat16_rn(data[i + 2] * cos + data[i] * sin);
    }
    if (!query) {
        const Bf16* values = src + kv;
        Bf16* vd = v + out_row * kv + hi * dim;
        for (int i = 0; i < 4; ++i) vd[lane + 32 * i] = values[lane + 32 * i];
    }
}

__device__ const Bf16* attention_row(const Bf16* draft, const Bf16* context, int64_t pos, int64_t at, int head) {
    return at < pos ? context + (at % W) * kv + head * dim : draft + (at - pos) * kv + head * dim;
}

template <bool FromDevice>
__global__ void attention_tiles(const Bf16* q, const Bf16* k, const Bf16* v, const Bf16* context_k,
                                const Bf16* context_v, int64_t pos_value, const int64_t* pos_device, float* partial) {
    __shared__ float scores[tile_keys];
    __shared__ float reduce[4];
    const int64_t pos = FromDevice ? *pos_device : pos_value;
    const int item = blockIdx.x, row = item / heads, head = item % heads;
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int kh = head / (heads / kv_heads);
    const int64_t end = pos + row;
    const int64_t first = max(int64_t{0}, pos - W + 1);
    const int64_t start = first + blockIdx.y * tile_keys;
    const int64_t left = max(int64_t{0}, end - W + 1);
    const Bf16* query = q + item * dim;
    for (int j = warp; j < tile_keys; j += 4) {
        const int64_t at = start + j;
        float dot = 0;
        if (at >= left && at <= end) {
            const Bf16* key = attention_row(k, context_k, pos, at, kh);
            for (int c = lane; c < dim; c += 32) dot = fmaf(float(query[c]), float(key[c]), dot);
        }
        dot = sum_warp(dot);
        if (!lane) scores[j] = at >= left && at <= end ? dot * 0.08838834765f : -CUDART_INF_F;
    }
    __syncthreads();
    float mx = scores[t];
    for (int d = 16; d > 0; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d));
    if (!lane) reduce[warp] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(reduce[0], reduce[1]), fmaxf(reduce[2], reduce[3]));
    __syncthreads();
    const float p = mx == -CUDART_INF_F ? 0 : expf(scores[t] - mx);
    scores[t] = p;
    const float sum = sum_warp(p);
    if (!lane) reduce[warp] = sum;
    __syncthreads();
    float value = 0;
    for (int j = 0; j < tile_keys && start + j <= end; ++j)
        if (scores[j] != 0) value = fmaf(scores[j], float(attention_row(v, context_v, pos, start + j, kh)[t]), value);
    float* out = partial + (item * gridDim.y + blockIdx.y) * (dim + 2);
    out[t] = value;
    if (!t) { out[dim] = mx; out[dim + 1] = reduce[0] + reduce[1] + reduce[2] + reduce[3]; }
}

__global__ void attention_join(const float* partial, Bf16* out, int splits) {
    const int item = blockIdx.x, col = threadIdx.x;
    __shared__ float weights[tiles], denom;
    const float* base = partial + item * splits * (dim + 2);
    if (!col) {
        float mx = -CUDART_INF_F, sum = 0;
        for (int t = 0; t < splits; ++t) mx = fmaxf(mx, base[t * (dim + 2) + dim]);
        for (int t = 0; t < splits; ++t) {
            weights[t] = expf(base[t * (dim + 2) + dim] - mx);
            sum += weights[t] * base[t * (dim + 2) + dim + 1];
        }
        denom = sum;
    }
    __syncthreads();
    float value = 0;
    for (int t = 0; t < splits; ++t) value = fmaf(weights[t], base[t * (dim + 2) + col], value);
    out[item * dim + col] = __float2bfloat16_rn(value / denom);
}

template <bool FromDevice>
__global__ void select_kernel(const float* logits, const int* ids, const Bf16* x, const Bf16* pred,
                              const Bf16* succ, int anchor_value, const int32_t* anchor_device, int count, int* out) {
    __shared__ float scores[top_k];
    __shared__ int previous;
    if (!threadIdx.x) previous = FromDevice ? *anchor_device : anchor_value;
    __syncthreads();
    const int c = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int i = 0; i < count; ++i) {
        const int token = ids[i * top_k + c];
        float correction = 0;
        if (token >= 0) {
            for (int r = lane; r < rank; r += 32)
                correction = fmaf(float(pred[previous * rank + r]) * float(x[i * rank + r]),
                                  float(succ[token * rank + r]), correction);
        }
        correction = sum_warp(correction);
        if (!lane) scores[c] = token < 0 ? -CUDART_INF_F : logits[i * vocab + token] + correction;
        __syncthreads();
        if (!threadIdx.x) {
            int best = 0;
            for (int j = 1; j < top_k; ++j) if (scores[j] > scores[best]) best = j;
            previous = ids[i * top_k + best];
            out[i] = previous;
        }
        __syncthreads();
    }
}

__device__ void unpack_bf16(uint4 packed, float* out) {
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i] = __uint_as_float(words[i] << 16);
        out[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
    }
}

// One warp per output channel; lanes split K in eight-element chunks to hide load latency.
__global__ void project_kernel(const Bf16* __restrict__ w, const Bf16* __restrict__ x, Bf16* __restrict__ y,
                               int rows, int n, int in) {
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

void project(const uint16_t* w, const uint16_t* x, uint16_t* y, int rows, int n, int in, cudaStream_t s) {
    project_kernel<<<(n + 7) / 8, 256, 0, s>>>(bf(w), bf(x), bf(y), rows, n, in);
}

void capture(const float* rows, uint16_t* out, int count, int slot, cudaStream_t s) {
    capture_kernel<<<(count * H + 255) / 256, 256, 0, s>>>(rows, bf(out), count, slot);
}
void widen(const uint16_t* src, float* dst, int count, cudaStream_t s) {
    widen_kernel<<<(count + 255) / 256, 256, 0, s>>>(bf(src), dst, count);
}
void norm(const uint16_t* x, const uint16_t* w, uint16_t* out, int rows, cudaStream_t s) {
    norm_kernel<<<rows, 256, 0, s>>>(bf(x), bf(w), bf(out));
}
void conv(const uint16_t* x, const uint16_t* delta, const uint16_t* base, uint16_t* out,
          bool post, uint16_t* residual, cudaStream_t s) {
    if (post) conv_kernel<true><<<B * H / 256, 256, 0, s>>>(bf(x), bf(delta), bf(base), nullptr, bf(residual));
    else conv_kernel<false><<<B * H / 256, 256, 0, s>>>(bf(x), bf(delta), bf(base), bf(out), nullptr);
}
void swiglu(const uint16_t* x, uint16_t* out, cudaStream_t s) {
    swiglu_kernel<<<B * ff / 256, 256, 0, s>>>(bf(x), bf(out));
}
void qkv(const uint16_t* x, const uint16_t* wq, const uint16_t* wk, uint16_t* q, uint16_t* k, uint16_t* v,
         int rows, int64_t pos, cudaStream_t s) {
    if (q) qkv_kernel<false, false><<<dim3(rows, heads + kv_heads), 32, 0, s>>>(
        bf(x), bf(wq), bf(wk), bf(q), bf(k), bf(v), pos, nullptr);
    else qkv_kernel<true, false><<<dim3(rows, kv_heads), 32, 0, s>>>(
        bf(x), nullptr, bf(wk), nullptr, bf(k), bf(v), pos, nullptr);
}
void attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* ck,
               const uint16_t* cv, int64_t pos, float* tmp, uint16_t* out, cudaStream_t s) {
    const int splits = ((int) std::min<int64_t>(pos, W - 1) + B + tile_keys - 1) / tile_keys;
    attention_tiles<false><<<dim3(B * heads, splits), dim, 0, s>>>(bf(q), bf(k), bf(v), bf(ck), bf(cv), pos, nullptr, tmp);
    attention_join<<<B * heads, dim, 0, s>>>(tmp, bf(out), splits);
}
void select(const float* logits, const int* ids, const uint16_t* x, const uint16_t* pred,
            const uint16_t* succ, int anchor, int count, int* out, cudaStream_t s) {
    select_kernel<false><<<1, top_k * 32, 0, s>>>(logits, ids, bf(x), bf(pred), bf(succ), anchor, nullptr, count, out);
}
void qkv_dev(const uint16_t* x, const uint16_t* wq, const uint16_t* wk, uint16_t* q, uint16_t* k, uint16_t* v,
             int rows, const int64_t* pos, cudaStream_t s) {
    if (q) qkv_kernel<false, true><<<dim3(rows, heads + kv_heads), 32, 0, s>>>(
        bf(x), bf(wq), bf(wk), bf(q), bf(k), bf(v), 0, pos);
    else qkv_kernel<true, true><<<dim3(rows, kv_heads), 32, 0, s>>>(
        bf(x), nullptr, bf(wk), nullptr, bf(k), bf(v), 0, pos);
}
void attention_dev(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* ck,
                   const uint16_t* cv, const int64_t* pos, float* tmp, uint16_t* out, cudaStream_t s) {
    attention_tiles<true><<<dim3(B * heads, tiles), dim, 0, s>>>(bf(q), bf(k), bf(v), bf(ck), bf(cv), 0, pos, tmp);
    attention_join<<<B * heads, dim, 0, s>>>(tmp, bf(out), tiles);
}
void select_dev(const float* logits, const int* ids, const uint16_t* x, const uint16_t* pred,
                const uint16_t* succ, const int32_t* anchor, int count, int* out, cudaStream_t s) {
    select_kernel<true><<<1, top_k * 32, 0, s>>>(logits, ids, bf(x), bf(pred), bf(succ), 0, anchor, count, out);
}
}  // namespace qwada::core::dflash2
