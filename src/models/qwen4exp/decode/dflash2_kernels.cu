#include "dflash2_kernels.hpp"

#include "qwada/kernels/elementwise.hpp"
#include "qwada/kernels/native_mmvq.hpp"
#include "qwada/models/qwen4exp/kernels/draft_projection.hpp"
#include "qwada/log.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdlib>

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

// Flash-Next taps the mean of the four post-layer residual streams, before the next mix.
__global__ void mean_kernel(const float* x, Bf16* out, int slot) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    const int row = blockIdx.y;
    x += row * hc * flash.width + col;
    float sum = x[0] + x[flash.width] + x[2 * flash.width] + x[3 * flash.width];
    out[(row * taps + slot) * flash.width + col] = __float2bfloat16_rn(sum * 0.25f);
}

__global__ void swiglu_kernel(const Bf16* x, Bf16* y, int width) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    x += blockIdx.y * 2 * width + col;
    const float g = float(x[0]);
    y[blockIdx.y * width + col] = __float2bfloat16_rn(g / (1.f + expf(-g)) * float(x[width]));
}

template <int Width>
__global__ void norm_kernel(const Bf16* x, const Bf16* weight, Bf16* out, bool centered, int per_block) {
    __shared__ float sums[8];
    const int row = blockIdx.x, t = threadIdx.x;
    x += (row + (per_block ? row / per_block + 1 : 0)) * Width;
    out += row * Width;
    float sum = 0;
    for (int col = t; col < Width; col += 256) {
        const float v = x[col];
        sum += v * v;
    }
    sum = sum_warp(sum);
    if ((t % 32) == 0) sums[t / 32] = sum;
    __syncthreads();
    sum = 0;
    for (int w = 0; w < 8; ++w) sum += sums[w];
    const float inv = rsqrtf(sum / Width + 1e-6f);
    for (int col = t; col < Width; col += 256)
        out[col] = __float2bfloat16_rn(float(x[col]) * inv * (centered ? 1.0f + float(weight[col]) : float(weight[col])));
}

template <bool Post, bool FloatOutput = false, int Width = H>
__global__ void conv_kernel(const Bf16* x, const Bf16* delta, const Bf16* base, Bf16* out, Bf16* residual,
                            int per_block, float* wide = nullptr, float limit = 0) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = i / Width, col = i % Width;
    const int group = col / 16;
    const Bf16* coef = delta + row * (Width / 4) + (Post ? 2 * (Width / 16) : 0) + group;
    const Bf16* filter = base + (Post ? 2 * Width : 0) + col;
    float value = (float(filter[0]) + float(coef[0])) * float(x[i]);
    if (row % per_block > 0) value = fmaf(float(filter[Width]) + float(coef[(Width / 16)]), float(x[i - Width]), value);
    const Bf16 rounded = __float2bfloat16_rn(value);
    if constexpr (FloatOutput) {
        const float f = rounded;
        wide[i] = limit > 0 ? fminf(limit, fmaxf(-limit, f)) : f;
    } else if constexpr (Post) {
        if (residual) residual[i] = __float2bfloat16_rn(float(residual[i]) + float(rounded));
        else out[i] = rounded;
    }
    else out[i] = rounded;
}

template <bool Context, int D, int R, bool Flash = false>
__device__ __forceinline__ void qkv_head(int row, const Bf16* x, const Bf16* wq, const Bf16* wk, Bf16* q, Bf16* k,
                                         Bf16* v, int64_t position, int capacity) {
    // One warp handles a head; each lane holds both rotary pairs.
    const int head = blockIdx.y, lane = threadIdx.x;
    constexpr int queries = Flash ? flash.queries : heads;
    constexpr int Q = D * queries, KV = D * (Flash ? flash.keys : kv_heads);
    const bool query = !Context && head < queries;
    const int hi = query ? head : head - (Context ? 0 : queries);
    const Bf16* src = x + row * (Context ? 2 * KV : Q + 2 * KV) + head * D;
    const Bf16* norm_weight = query ? wq : wk;
    float data[D / 32];
    float square = 0;
    for (int i = 0; i < D / 32; ++i) {
        data[i] = src[lane + i * 32];
        square += data[i] * data[i];
    }
    const float inv = rsqrtf(sum_warp(square) / D + 1e-6f);
    for (int i = 0; i < D / 32; ++i) {
        const float weight = norm_weight[lane + i * 32];
        data[i] = float(__float2bfloat16_rn(data[i] * inv * (D == dim ? weight : 1.0f + weight)));
    }
    const int out_row = Context ? (int) (position % (D == dim ? W : capacity)) : row;
    Bf16* dst = query ? q + row * Q + hi * D : k + out_row * KV + hi * D;
    for (int i = 0; i < R / 64; ++i) {
        const int col = lane + i * 32;
        float sin, cos;
        sincosf((float) position * expf(-logf(Flash ? 10000.0f : 10000000.0f) * col / (R / 2)), &sin, &cos);
        dst[col] = __float2bfloat16_rn(data[i] * cos - data[i + R / 64] * sin);
        dst[col + R / 2] = __float2bfloat16_rn(data[i + R / 64] * cos + data[i] * sin);
    }
    for (int i = R / 32; i < D / 32; ++i) dst[lane + 32 * i] = __float2bfloat16_rn(data[i]);
    if (!query) {
        const Bf16* values = src + KV;
        Bf16* vd = v + out_row * KV + hi * D;
        for (int i = 0; i < D / 32; ++i) vd[lane + 32 * i] = values[lane + 32 * i];
    }
}

template <bool Context, bool FromDevice, int D = dim, int R = D, bool Flash = false>
__global__ void qkv_kernel(const Bf16* x, const Bf16* wq, const Bf16* wk, Bf16* q, Bf16* k,
                          Bf16* v, int64_t pos_value, const int64_t* pos_device, int per_block, int capacity) {
    const int row = blockIdx.x;
    const int64_t position = FromDevice ? pos_device[row / per_block] + row % per_block : pos_value + row;
    qkv_head<Context, D, R, Flash>(row, x, wq, wk, q, k, v, position, capacity);
}

// Kept rows of a window over several conversations, each into its own conversation's rings.
template <int D, int R, bool Flash>
__global__ void store_rows_kernel(const __grid_constant__ StoreRows s, const Bf16* x) {
    const auto& at = s.row[blockIdx.x];
    const auto& ring = s.ring[at.ring];
    const int layer = s.layer + blockIdx.z;
    constexpr int width = 2 * D * (Flash ? flash.keys : kv_heads);
    qkv_head<true, D, R, Flash>(at.from, x + (size_t) blockIdx.z * s.rows * width, nullptr,
                                reinterpret_cast<const Bf16*>(s.norm[layer]), nullptr,
                                reinterpret_cast<Bf16*>(ring.k[layer]), reinterpret_cast<Bf16*>(ring.v[layer]), at.pos,
                                layer == taps - 1 ? ring.capacity : W);
}

// The context rows of every block's conversation into the block's own copy of the draft vocabulary.
__global__ void context_ids_kernel(const BlockContext* blocks, int32_t* maps, int stride, int first) {
    maps[(size_t) blockIdx.x * stride + first + threadIdx.x] = blocks[blockIdx.x].draft_rows[first + threadIdx.x];
}

// Candidates index a row of `stride` logits; `map`, when given, turns that index into the token id.  `conf`, when
// given, gets each pick's softmax share among the candidates' scores.
// Each 256-wide selector entry is exactly one GGML Q4_K block. Only the
// predecessor and the top-k successors are read at each speculative position.
template <bool Q4>
__device__ __forceinline__ float code(const void* table, int token, int index) {
    if constexpr (!Q4) return float(static_cast<const Bf16*>(table)[token * rank + index]);
    static_assert(rank == 256);
    const auto* block = static_cast<const uint8_t*>(table) + token * 144;
    const auto* scales = block + 4;
    const int g = index / 32;
    const int scale = g < 4 ? scales[g] & 63 : (scales[g + 4] & 15) | ((scales[g - 4] >> 6) << 4);
    const int minval = g < 4 ? scales[g + 4] & 63 : (scales[g + 4] >> 4) | ((scales[g] >> 6) << 4);
    const int q = (block[16 + (g / 2) * 32 + index % 32] >> (4 * (g & 1))) & 15;
    const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(block));
    return dm.x * scale * q - dm.y * minval;
}

template <bool FromDevice, bool Q4 = false>
__global__ void select_kernel(const float* logits, const int* ids, const int32_t* map, int stride, const Bf16* x,
                              const void* pred, const void* succ, int anchor_value, const int32_t* anchor_device,
                              int anchor_stride, int map_stride, int count, int* out, float* conf) {
    const size_t block = blockIdx.x;
    logits += block * count * stride;
    ids += block * count * top_k;
    x += block * count * rank;
    out += block * count;
    if (conf) conf += block * count;
    if (map) map += block * map_stride;
    __shared__ float scores[top_k];
    __shared__ int tokens[top_k];
    __shared__ int previous;
    if (!threadIdx.x) previous = FromDevice ? anchor_device[block * anchor_stride] : anchor_value;
    __syncthreads();
    const int c = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int i = 0; i < count; ++i) {
        const int id = ids[i * top_k + c];
        const int token = id < 0 || !map ? id : map[id];
        float correction = 0;
        if (token >= 0) {
            for (int r = lane; r < rank; r += 32)
                correction = fmaf(code<Q4>(pred, previous, r) * float(x[i * rank + r]),
                                  code<Q4>(succ, token, r), correction);
        }
        correction = sum_warp(correction);
        if (!lane) {
            scores[c] = token < 0 ? -CUDART_INF_F : logits[(size_t) i * stride + id] + correction;
            tokens[c] = token;
        }
        __syncthreads();
        if (!threadIdx.x) {
            int best = 0;
            for (int j = 1; j < top_k; ++j) if (scores[j] > scores[best]) best = j;
            previous = tokens[best];
            out[i] = previous;
            if (conf) {
                float sum = 0;
                for (int j = 0; j < top_k; ++j) sum += __expf(scores[j] - scores[best]);
                conf[i] = 1.0f / sum;
            }
        }
        __syncthreads();
    }
}

// The decode block leaves the second eight rows of the MMA empty.
__device__ __forceinline__ void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1,
                                          uint32_t a1 = 0, uint32_t a3 = 0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

constexpr int kProjWarps = 8;   // warps per block, splitting K
constexpr int kProjBatch = 8;   // 32-value chunks loaded ahead per warp

// Eight output channels per block on tensor cores, eight tokens as the MMA's rows.  Lane (g, t) loads values 8 t .. 8 t
// + 7 of every 32-value chunk of channel g's weights and token g's row; the MMA's k order is permuted alike in both
// operands (values 0-3 in the first MMA, 4-7 in the second).  Tokens past `rows` are zeros, so a token's outputs do not
// depend on the others.  The warps' sums are added in warp order.
__device__ __forceinline__ void project_tile(const Bf16* __restrict__ w, const Bf16* __restrict__ x,
                                             Bf16* __restrict__ y, int rows, int n, int in) {
    __shared__ float part[kProjWarps][B][8];
    const int first = blockIdx.y * B;
    rows = min(rows - first, B);
    x += (size_t) first * in;
    y += (size_t) first * n;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int c0 = blockIdx.x * 8;
    const int chunks = in / 32, per = (chunks + kProjWarps - 1) / kProjWarps;
    const int q0 = warp * per, q1 = min(chunks, q0 + per);
    const bool live = g < rows;
    const uint4* wr = reinterpret_cast<const uint4*>(w + (size_t) (c0 + g) * in) + t;
    const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t) (live ? g : 0) * in) + t;
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int q = q0; q < q1; q += kProjBatch) {
        uint4 wv[kProjBatch], xv[kProjBatch];
#pragma unroll
        for (int i = 0; i < kProjBatch; ++i) {
            const bool on = q + i < q1;
            wv[i] = on ? __ldg(wr + 4 * (q + i)) : make_uint4(0u, 0u, 0u, 0u);
            xv[i] = on && live ? __ldg(xr + 4 * (q + i)) : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncwarp();   // no load sinks below it: the batch's loads are all in flight before its first MMA
#pragma unroll
        for (int i = 0; i < kProjBatch; ++i) {
            mma_bf16(c, xv[i].x, xv[i].y, wv[i].x, wv[i].y);
            mma_bf16(c, xv[i].z, xv[i].w, wv[i].z, wv[i].w);
        }
    }
    part[warp][g][2 * t] = c[0];
    part[warp][g][2 * t + 1] = c[1];
    __syncthreads();
    if (threadIdx.x < B * 8) {
        const int r = threadIdx.x >> 3, j = threadIdx.x & 7;
        if (r < rows) {
            float sum = 0.0f;
#pragma unroll
            for (int v = 0; v < kProjWarps; ++v) sum += part[v][r][j];
            y[(size_t) r * n + c0 + j] = __float2bfloat16_rn(sum);
        }
    }
}

__global__ void __launch_bounds__(32 * kProjWarps) project_kernel(const Bf16* __restrict__ w, const Bf16* __restrict__ x,
                                                                  Bf16* __restrict__ y, int rows, int n, int in) {
    project_tile(w, x, y, rows, n, in);
}

__host__ __device__ const Bf16* bf(const uint16_t* x) { return reinterpret_cast<const Bf16*>(x); }
__host__ __device__ Bf16* bf(uint16_t* x) { return reinterpret_cast<Bf16*>(x); }

// A prompt block computes 16 tokens by 32 channels. Each warp owns the same K slice as
// project_tile, with both halves of the MMA populated and the inputs reused across channels.
constexpr int kPromptRows = 16, kPromptCols = 32;
__device__ __forceinline__ void prompt_tile(const Bf16* w, const Bf16* x, Bf16* y, int rows, int n, int in) {
    constexpr int groups = kPromptCols / 8;
    static_assert(kProjWarps == 2 * groups && kPromptRows == 16);
    __shared__ float2 part[kProjWarps][groups][2][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int row = blockIdx.y * kPromptRows + g, col = blockIdx.x * kPromptCols;
    const int per = in / (32 * kProjWarps);
    float acc[groups][4] = {};
    for (int i = 0; i < per; ++i) {
        const int offset = (warp * per + i) * 32 + 8 * t;
        auto input = [&](int r) {
            return r < rows ? __ldg(reinterpret_cast<const uint4*>(x + r * in + offset)) : make_uint4(0, 0, 0, 0);
        };
        const uint4 a = input(row), b = input(row + 8);
#pragma unroll
        for (int j = 0; j < groups; ++j) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(w + (col + j * 8 + g) * in + offset));
            mma_bf16(acc[j], a.x, a.y, v.x, v.y, b.x, b.y);
            mma_bf16(acc[j], a.z, a.w, v.z, v.w, b.z, b.w);
        }
    }
    // Keep adjacent lanes together in shared memory. Each thread reduces one output pair.
#pragma unroll
    for (int j = 0; j < groups; ++j) {
        part[warp][j][0][lane] = make_float2(acc[j][0], acc[j][1]);
        part[warp][j][1][lane] = make_float2(acc[j][2], acc[j][3]);
    }
    __syncthreads();
    const int r = row + (warp & 1) * 8;
    if (r < rows) {
        float2 sum = {};
#pragma unroll
        for (int i = 0; i < kProjWarps; ++i) {
            const float2 p = part[i][warp / 2][warp & 1][lane];
            sum.x += p.x;
            sum.y += p.y;
        }
        const int at = r * n + col + (warp / 2) * 8 + t * 2;
        y[at] = __float2bfloat16_rn(sum.x);
        y[at + 1] = __float2bfloat16_rn(sum.y);
    }
}

__global__ void project_prompt(const Bf16* w, const Bf16* x, Bf16* y, int rows, int n, int in) {
    prompt_tile(w, x, y, rows, n, in);
}

__global__ void project_prompt_context(ContextLayers layers, const Bf16* x, Bf16* y, int rows) {
    const int i = blockIdx.z;
    prompt_tile(bf(layers.layer[i].projection), x, y + i * rows * 2 * kv, rows, 2 * kv, H);
}

// The layers read the same hidden rows, with disjoint projection buffers and cache rings.
__global__ void project_context(ContextLayers layers, const Bf16* x, Bf16* y, int rows) {
    const int i = blockIdx.z;
    project_tile(bf(layers.layer[i].projection), x, y + i * rows * 2 * kv, rows, 2 * kv, H);
}

__global__ void store_context(ContextLayers layers, const Bf16* y, int64_t pos) {
    const auto& layer = layers.layer[blockIdx.z];
    const int row = blockIdx.x;
    qkv_head<true, dim, dim>(row, y + blockIdx.z * gridDim.x * 2 * kv, nullptr, bf(layer.norm), nullptr,
                             bf(layer.keys), bf(layer.values), pos + row, W);
}
}  // namespace

void project_layers(const ContextLayers& layers, const uint16_t* x, uint16_t* scratch, int rows, cudaStream_t s) {
    static_assert((2 * kv) % kPromptCols == 0 && H % (32 * kProjWarps) == 0);
    if (rows >= kPromptRows) {
        const dim3 grid(2 * kv / kPromptCols, (rows + kPromptRows - 1) / kPromptRows, taps);
        project_prompt_context<<<grid, 32 * kProjWarps, 0, s>>>(layers, bf(x), bf(scratch), rows);
    } else {
        const dim3 grid(2 * kv / 8, (rows + B - 1) / B, taps);
        project_context<<<grid, 32 * kProjWarps, 0, s>>>(layers, bf(x), bf(scratch), rows);
    }
}

void append_context(const ContextLayers& layers, const uint16_t* x, uint16_t* scratch, int rows, int64_t pos,
                    cudaStream_t s) {
    project_layers(layers, x, scratch, rows, s);
    store_context<<<dim3(rows, kv_heads, taps), 32, 0, s>>>(layers, bf(scratch), pos);
}

void project(const uint16_t* w, const uint16_t* x, uint16_t* y, int rows, int n, int in, cudaStream_t s) {
    if (n % 8 != 0 || in % 32 != 0) {
        qwada::log::error("qwada", "dflash2 project: %d outputs and %d inputs need multiples of 8 and 32", n, in);
        std::exit(1);
    }
    if (rows >= kPromptRows && n % kPromptCols == 0 && in % (32 * kProjWarps) == 0) {
        const dim3 grid(n / kPromptCols, (rows + kPromptRows - 1) / kPromptRows);
        project_prompt<<<grid, 32 * kProjWarps, 0, s>>>(bf(w), bf(x), bf(y), rows, n, in);
        return;
    }
    project_kernel<<<dim3(n / 8, (rows + B - 1) / B), 32 * kProjWarps, 0, s>>>(bf(w), bf(x), bf(y), rows, n, in);
}

void project_q4_k(const uint8_t* w, const uint16_t* x, uint16_t* y, int rows, int n, int in,
                  uint8_t* scratch_q8, cudaStream_t s) {
    kernels::native_quantize_q8_1_bf16(x, scratch_q8, in, rows, s);
    kernels::draft_q4_k_mmvq(w, scratch_q8, y, in, n, rows, s);
}

void capture_mean(const float* residual, uint16_t* out, int count, int slot, cudaStream_t s) {
    mean_kernel<<<dim3(flash.width / 256, count), 256, 0, s>>>(residual, bf(out), slot);
}
void swiglu(const uint16_t* gate_up, uint16_t* dst, int rows, int width, cudaStream_t s) {
    swiglu_kernel<<<dim3(width / 256, rows), 256, 0, s>>>(bf(gate_up), bf(dst), width);
}
void capture(const float* rows, uint16_t* out, int count, int slot, cudaStream_t s) {
    capture_kernel<<<(count * H + 255) / 256, 256, 0, s>>>(rows, bf(out), count, slot);
}
void widen(const uint16_t* src, float* dst, int count, cudaStream_t s) {
    widen_kernel<<<(count + 255) / 256, 256, 0, s>>>(bf(src), dst, count);
}
void norm(const uint16_t* x, const uint16_t* w, uint16_t* out, int rows, cudaStream_t s, bool centered, int width,
          int per_block) {
    if (width == flash.width)
        norm_kernel<flash.width><<<rows, 256, 0, s>>>(bf(x), bf(w), bf(out), centered, per_block);
    else norm_kernel<H><<<rows, 256, 0, s>>>(bf(x), bf(w), bf(out), centered, per_block);
}
void conv(const uint16_t* x, const uint16_t* delta, const uint16_t* base, uint16_t* out,
          int rows, bool post, uint16_t* residual, cudaStream_t s, int width, int per_block) {
    if (width == flash.width) {
        if (post) conv_kernel<true, false, flash.width><<<rows * width / 256, 256, 0, s>>>(
            bf(x), bf(delta), bf(base), bf(out), bf(residual), per_block);
        else conv_kernel<false, false, flash.width><<<rows * width / 256, 256, 0, s>>>(
            bf(x), bf(delta), bf(base), bf(out), nullptr, per_block);
    } else if (post) conv_kernel<true><<<rows * H / 256, 256, 0, s>>>(bf(x), bf(delta), bf(base), bf(out), bf(residual),
                                                                      per_block);
    else conv_kernel<false><<<rows * H / 256, 256, 0, s>>>(bf(x), bf(delta), bf(base), bf(out), nullptr, per_block);
}
void qkv(const uint16_t* x, const uint16_t* wq, const uint16_t* wk, uint16_t* q, uint16_t* k, uint16_t* v,
         int rows, int64_t pos, cudaStream_t s) {
    if (q) qkv_kernel<false, false><<<dim3(rows, heads + kv_heads), 32, 0, s>>>(
        bf(x), bf(wq), bf(wk), bf(q), bf(k), bf(v), pos, nullptr, rows, W);
    else qkv_kernel<true, false><<<dim3(rows, kv_heads), 32, 0, s>>>(
        bf(x), nullptr, bf(wk), nullptr, bf(k), bf(v), pos, nullptr, rows, W);
}
void select(const float* logits, const int* ids, const uint16_t* x, const uint16_t* pred,
            const uint16_t* succ, int anchor, int count, int* out, cudaStream_t s, const int32_t* map, int stride) {
    select_kernel<false><<<1, top_k * 32, 0, s>>>(logits, ids, map, stride, bf(x), bf(pred), bf(succ), anchor, nullptr,
                                                  1, 0, count, out, nullptr);
}
void store_kv(const uint16_t* x, const uint16_t* wk, uint16_t* k, uint16_t* v, int rows,
              int64_t pos, bool flash_next, cudaStream_t s) {
    if (flash_next) qkv_kernel<true, false, dim, dim, true><<<dim3(rows, flash.keys), 32, 0, s>>>(
        bf(x), nullptr, bf(wk), nullptr, bf(k), bf(v), pos, nullptr, rows, W);
    else qkv(x, nullptr, wk, nullptr, k, v, rows, pos, s);
}
void qkv_dev(const uint16_t* x, const uint16_t* wq, const uint16_t* wk, uint16_t* q, uint16_t* k, uint16_t* v,
             int rows, const int64_t* pos, cudaStream_t s, bool flash_next, int per_block) {
    if (flash_next) qkv_kernel<false, true, dim, dim, true><<<dim3(rows, flash.queries + flash.keys), 32, 0, s>>>(
        bf(x), bf(wq), bf(wk), bf(q), bf(k), bf(v), 0, pos, per_block, W);
    else if (q) qkv_kernel<false, true><<<dim3(rows, heads + kv_heads), 32, 0, s>>>(
        bf(x), bf(wq), bf(wk), bf(q), bf(k), bf(v), 0, pos, per_block, W);
    else qkv_kernel<true, true><<<dim3(rows, kv_heads), 32, 0, s>>>(
        bf(x), nullptr, bf(wk), nullptr, bf(k), bf(v), 0, pos, per_block, W);
}
void select_dev(const float* logits, const int* ids, const uint16_t* x, const void* pred,
                const void* succ, const int32_t* anchor, int count, int* out, float* conf, cudaStream_t s,
                const int32_t* map, int stride, bool q4_codebooks, int blocks, int anchor_stride,
                int map_stride) {
    if (q4_codebooks)
        select_kernel<true, true><<<blocks, top_k * 32, 0, s>>>(logits, ids, map, stride, bf(x), pred, succ, 0, anchor,
                                                               anchor_stride, map_stride, count, out, conf);
    else
        select_kernel<true><<<blocks, top_k * 32, 0, s>>>(logits, ids, map, stride, bf(x), pred, succ, 0, anchor,
                                                         anchor_stride, map_stride, count, out, conf);
}

void conv_post_f32(const uint16_t* x, const uint16_t* delta, const uint16_t* base, float* out,
                   int rows, float clip, cudaStream_t s) {
    conv_kernel<true, true><<<rows * H / 256, 256, 0, s>>>(bf(x), bf(delta), bf(base), nullptr, nullptr, B, out, clip);
}

void dmtp_context_kv(const uint16_t* x, const uint16_t* wk, uint16_t* k, uint16_t* v,
                     int rows, int64_t pos, int capacity, cudaStream_t s) {
    qkv_kernel<true, false, dmtp_dim, 64><<<dim3(rows, kv_heads), 32, 0, s>>>(
        bf(x), nullptr, bf(wk), nullptr, bf(k), bf(v), pos, nullptr, rows, capacity);
}
void dmtp_qkv(const uint16_t* x, const uint16_t* wq, const uint16_t* wk, uint16_t* q, uint16_t* k,
              uint16_t* v, const int64_t* pos, cudaStream_t s, int blocks) {
    qkv_kernel<false, true, dmtp_dim, 64><<<dim3(blocks * B, heads + kv_heads), 32, 0, s>>>(
        bf(x), bf(wq), bf(wk), bf(q), bf(k), bf(v), 0, pos, B, W);
}
void store_rows(const StoreRows& rows, const uint16_t* x, int layers, bool dmtp, bool flash_next, cudaStream_t s) {
    const dim3 grid(rows.n, flash_next ? flash.keys : kv_heads, layers);
    if (dmtp) store_rows_kernel<dmtp_dim, 64, false><<<grid, 32, 0, s>>>(rows, bf(x));
    else if (flash_next) store_rows_kernel<dim, dim, true><<<grid, 32, 0, s>>>(rows, bf(x));
    else store_rows_kernel<dim, dim, false><<<grid, 32, 0, s>>>(rows, bf(x));
}
void context_ids(const BlockContext* blocks, int32_t* maps, int stride, int first, int n, cudaStream_t s) {
    context_ids_kernel<<<n, context_rows, 0, s>>>(blocks, maps, stride, first);
}
namespace {
__global__ void dmtp_gate_kernel(Bf16* x, const Bf16* gate) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] = __float2bfloat16_rn(float(x[i]) * float(__float2bfloat16_rn(1 / (1 + expf(-float(gate[i]))))));
}
__global__ void dmtp_stack_kernel(const Bf16* x, const Bf16* delta, float* stack) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    float value = x[row * H + col];
    if (row % B == 1) value = float(__float2bfloat16_rn(value + float(delta[row / B * H + col])));
#pragma unroll
    for (int c = 0; c < hc; ++c) stack[(row * hc + c) * H + col] = value;
}

__global__ void first_heads_kernel(const BlockContext* blocks, Bf16* out) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    out[blockIdx.y * H + col] = __float2bfloat16_rn(blocks[blockIdx.y].first_head[col]);
}

}
void first_heads(const BlockContext* blocks, uint16_t* out, int n, cudaStream_t s) {
    first_heads_kernel<<<dim3(H / 256, n), 256, 0, s>>>(blocks, bf(out));
}
void dmtp_gate(uint16_t* x, const uint16_t* gate, cudaStream_t s, int blocks) {
    dmtp_gate_kernel<<<blocks * B * dmtp_q / 256, 256, 0, s>>>(bf(x), bf(gate));
}
void dmtp_condition_stack(const uint16_t* embedding, const uint16_t* delta, float* stack, cudaStream_t s, int blocks) {
    dmtp_stack_kernel<<<dim3(H / 256, blocks * B), 256, 0, s>>>(bf(embedding), bf(delta), stack);
}
}  // namespace qwada::core::dflash2
