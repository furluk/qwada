// Draft projections for all rows of a graph at once. The weights are decoded to BF16 on the fly and multiplied on tensor
// cores, 16 matrix rows by up to 32 draft rows per warp, so the drafts of several conversations read them once.
#include "dflash2_kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace qwada::core::dflash2 {
namespace {

using Bf16 = __nv_bfloat16;
constexpr int kWarps = 8;   // of a connection read's block
constexpr int kThreads = 32 * kWarps;

// 16 matrix rows by 8 draft rows over 16 values. Lane (g, t) holds rows g (a0, a2) and g + 8 (a1, a3) of A, row g of B.
__device__ __forceinline__ void mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                    uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t byte_at(uint32_t w, int i) { return (w >> (8 * i)) & 255u; }

// A format's block of 256 weights is read in parts. Lane t decodes values 8 t .. 8 t + 7 of each 32-value chunk of a
// part into four BF16 pairs. The integer goes into the mantissa of a float in [1, 2), so scaling it is one fma.
struct Q4 {
    static constexpr int bytes = 144, parts = 4, chunks = 2;
    struct Head { uint4 h; };
    struct Part { uint2 q; };
    __device__ static __forceinline__ Head head(const uint8_t* b) { return {__ldg(reinterpret_cast<const uint4*>(b))}; }
    __device__ static __forceinline__ Part part(const uint8_t* b, int p, int t) {
        return {__ldg(reinterpret_cast<const uint2*>(b + 16 + 32 * p) + t)};
    }
    __device__ static __forceinline__ void decode(const Head& head, const Part& v, int p, int c, int, uint32_t (&out)[4]) {
        const int g = 2 * p + c;
        const uint32_t s0 = head.h.y, s1 = head.h.z, s2 = head.h.w;
        const uint32_t scale = g < 4 ? byte_at(s0, g) & 63u : (byte_at(s2, g - 4) & 15u) | ((byte_at(s0, g - 4) >> 6) << 4);
        const uint32_t low = g < 4 ? byte_at(s1, g) & 63u : (byte_at(s2, g - 4) >> 4) | ((byte_at(s1, g - 4) >> 6) << 4);
        const __half2 d = *reinterpret_cast<const __half2*>(&head.h.x);
        const float a = 16.0f * __low2float(d) * (float) scale;
        const float b = -a - __high2float(d) * (float) low;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = (i < 2 ? v.q.x : v.q.y) >> (16 * (i & 1) + 4 * c);
            const float lo = __uint_as_float(((w << 19) & 0x00780000u) | 0x3f800000u);
            const float hi = __uint_as_float(((w << 11) & 0x00780000u) | 0x3f800000u);
            out[i] = pack(fmaf(a, lo, b), fmaf(a, hi, b));
        }
    }
};

// 2-byte aligned
__device__ __forceinline__ uint2 load8(const uint8_t* p) {
    const auto at = reinterpret_cast<uintptr_t>(p);
    const auto* q = reinterpret_cast<const uint32_t*>(at & ~(uintptr_t) 3);
    const uint32_t shift = (uint32_t) (at & 2) * 8;
    const uint32_t mid = __ldg(q + 1);
    return make_uint2(__funnelshift_r(__ldg(q), mid, shift), __funnelshift_r(mid, shift ? __ldg(q + 2) : 0u, shift));
}

struct Q6 {
    static constexpr int bytes = 210, parts = 2, chunks = 4;
    struct Head { float d; };
    struct Part { uint2 low, high, top, scale; };
    __device__ static __forceinline__ Head head(const uint8_t* b) {
        return {__half2float(*reinterpret_cast<const __half*>(b + 208))};
    }
    __device__ static __forceinline__ Part part(const uint8_t* b, int p, int t) {
        const uint8_t* q = b + 64 * p + 8 * t;
        return {load8(q), load8(q + 32), load8(b + 128 + 32 * p + 8 * t), load8(b + 192 + 8 * p)};
    }
    __device__ static __forceinline__ void decode(const Head& head, const Part& v, int, int c, int t, uint32_t (&out)[4]) {
        const int s = 2 * c + (t >> 1);
        const int scale = (int) (int8_t) (uint8_t) byte_at(s < 4 ? v.scale.x : v.scale.y, s & 3);
        const float a = 64.0f * head.d * (float) scale, b = -1.5f * a;
        const uint2 low = c & 1 ? v.high : v.low;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t l = ((i ? low.y : low.x) >> (c & 2 ? 4 : 0)) & 0x0f0f0f0fu;
            const uint32_t q = l | (((i ? v.top.y : v.top.x) >> (2 * c) & 0x03030303u) << 4);
            float f[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                f[j] = fmaf(a, __uint_as_float(((j == 3 ? q >> 7 : q << ((17 - 8 * j) & 31)) & 0x007e0000u) | 0x3f800000u), b);
            out[2 * i] = pack(f[0], f[1]);
            out[2 * i + 1] = pack(f[2], f[3]);
        }
    }
};

template <class T>
__device__ __forceinline__ void put(T& y, float v) {
    if constexpr (std::is_same_v<T, Bf16>) y = __float2bfloat16_rn(v);
    else y = v;
}

// A block computes `Tiles` groups of 16 outputs for every draft row, then the groups a grid further on; with SwiGlu the
// second group is the first one's up projection. y[c * stride + r] is output r of draft row c. `map` picks the matrix row
// of an output, none if negative. The weights of the next step are loaded while this one is computed.
template <class F, int Warps, int Tiles, int Groups, bool SwiGlu, class Out>
__global__ void __launch_bounds__(32 * Warps) wide_kernel(const uint8_t* __restrict__ w, const Bf16* __restrict__ x,
                                                          Out* __restrict__ y, int cols, int n_out, int n_in, int stride,
                                                          const int32_t* __restrict__ map) {
    __shared__ float2 part[Warps][Tiles][Groups][2][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const size_t row_bytes = (size_t) (n_in / 256) * F::bytes;
    const int per_tile = SwiGlu ? 16 : 16 * Tiles, count = SwiGlu ? n_out / 2 : n_out;
    auto first = [&](int at, int m) { return SwiGlu ? at + m * (n_out / 2) : at + m * 16; };
    struct Rows { const uint8_t* at[Tiles][2]; };
    struct Step {
        typename F::Head head[Tiles][2];
        typename F::Part raw[Tiles][2];
    };
    auto rows_of = [&](int at) {
        Rows rows;
#pragma unroll
        for (int m = 0; m < Tiles; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = min(first(at, m) + g + 8 * h, n_out - 1);
                rows.at[m][h] = w + (size_t) (map ? max(__ldg(map + r), 0) : r) * row_bytes;
            }
        return rows;
    };
    auto load = [&](const Rows& rows, int block, int p, Step& step) {
#pragma unroll
        for (int m = 0; m < Tiles; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint8_t* b = rows.at[m][h] + block * F::bytes;
                if (p == 0) step.head[m][h] = F::head(b);
                step.raw[m][h] = F::part(b, p, t);
            }
    };
    const int step_out = (int) gridDim.x * per_tile;
    int at = (int) blockIdx.x * per_tile;
    Rows rows = rows_of(at);
    Step now;
    load(rows, warp, 0, now);
    for (; at < count; at += step_out) {
        const bool more = at + step_out < count;
        Rows next_rows;
        if (more) next_rows = rows_of(at + step_out);
        float acc[Tiles][Groups][4] = {};
        for (int block = warp; block < n_in / 256; block += Warps) {
#pragma unroll
            for (int p = 0; p < F::parts; ++p) {
                Step next = now;
                if (p + 1 < F::parts) load(rows, block, p + 1, next);
                else if (block + Warps < n_in / 256) load(rows, block + Warps, 0, next);
                else if (more) load(next_rows, warp, 0, next);
#pragma unroll
                for (int c = 0; c < F::chunks; ++c) {
                    const int in = block * 256 + (p * F::chunks + c) * 32 + 8 * t;
                    uint4 b[Groups];
#pragma unroll
                    for (int j = 0; j < Groups; ++j)
                        b[j] = 8 * j + g < cols ? __ldg(reinterpret_cast<const uint4*>(x + (size_t) (8 * j + g) * n_in + in))
                                                : make_uint4(0, 0, 0, 0);
#pragma unroll
                    for (int m = 0; m < Tiles; ++m) {
                        uint32_t a[2][4];
                        F::decode(now.head[m][0], now.raw[m][0], p, c, t, a[0]);
                        F::decode(now.head[m][1], now.raw[m][1], p, c, t, a[1]);
#pragma unroll
                        for (int j = 0; j < Groups; ++j) {
                            mma(acc[m][j], a[0][0], a[1][0], a[0][1], a[1][1], b[j].x, b[j].y);
                            mma(acc[m][j], a[0][2], a[1][2], a[0][3], a[1][3], b[j].z, b[j].w);
                        }
                    }
                }
                now = next;
            }
        }
#pragma unroll
        for (int m = 0; m < Tiles; ++m)
#pragma unroll
            for (int j = 0; j < Groups; ++j) {
                part[warp][m][j][0][lane] = make_float2(acc[m][j][0], acc[m][j][1]);
                part[warp][m][j][1][lane] = make_float2(acc[m][j][2], acc[m][j][3]);
            }
        __syncthreads();
        auto total = [&](int m, int j, int h, int l) {
            float2 sum = part[0][m][j][h][l];
#pragma unroll
            for (int i = 1; i < Warps; ++i) {
                sum.x += part[i][m][j][h][l].x;
                sum.y += part[i][m][j][h][l].y;
            }
            return sum;
        };
        for (int i = threadIdx.x; i < (SwiGlu ? 1 : Tiles) * Groups * 64; i += 32 * Warps) {
            const int m = i / (Groups * 64), j = i / 64 % Groups, h = i / 32 % 2, l = i % 32;
            const int r = first(at, m) + 8 * h + l / 4, c = 8 * j + 2 * (l % 4);
            if (r >= n_out) continue;
            float2 v = total(m, j, h, l);
            if constexpr (SwiGlu) {
                const float2 up = total(1, j, h, l);
                v.x = v.x / (1.0f + expf(-v.x)) * up.x;
                v.y = v.y / (1.0f + expf(-v.y)) * up.y;
            } else if (map && map[r] < 0) {
                v.x = v.y = -CUDART_INF_F;
            }
            if (c < cols) put(y[(size_t) c * stride + r], v.x);
            if (c + 1 < cols) put(y[(size_t) (c + 1) * stride + r], v.y);
        }
        if (!more) break;
        rows = next_rows;
        __syncthreads();
    }
}

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("wide draft projection: ") + cudaGetErrorString(e));
}

template <class F, int Warps, int Tiles, int Groups, bool SwiGlu, class Out>
void launch_grid(const void* w, const uint16_t* x, Out* y, int cols, int n_out, int n_in, int stride, const int32_t* map,
                 cudaStream_t s) {
    const auto kernel = wide_kernel<F, Warps, Tiles, Groups, SwiGlu, Out>;
    static const int resident = [&] {   // the drafter runs on one device
        int device = 0, sms = 0, blocks = 0;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, 32 * Warps, 0));
        return sms * blocks;
    }();
    const int tiles = ((SwiGlu ? n_out / 2 : n_out) + 16 * (SwiGlu ? 1 : Tiles) - 1) / (16 * (SwiGlu ? 1 : Tiles));
    kernel<<<std::min(tiles, resident), 32 * Warps, 0, s>>>(static_cast<const uint8_t*>(w), reinterpret_cast<const Bf16*>(x), y,
                                                            cols, n_out, n_in, stride, map);
}

template <class F, int Tiles, bool SwiGlu, class Out>
void launch(const void* w, const uint16_t* x, Out* y, int cols, int n_out, int n_in, int stride, const int32_t* map,
            cudaStream_t s) {
    auto go = [&]<int Groups>() {
        // ten blocks a row, as many for every warp
        if (n_in == 2560) launch_grid<F, 10 / Tiles, Tiles, Groups, SwiGlu>(w, x, y, cols, n_out, n_in, stride, map, s);
        else launch_grid<F, 8, Tiles, Groups, SwiGlu>(w, x, y, cols, n_out, n_in, stride, map, s);
    };
    if (cols <= 8) go.template operator()<1>();
    else if (cols <= 16) go.template operator()<2>();
    else if (cols <= 24) go.template operator()<3>();
    else go.template operator()<4>();
}

void need(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(what);
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// One stream of one draft row: the previous half's write, then the scaled norm.
__global__ void hc_norm_kernel(float* stack, const float* block_out, const float* injection, const float* weight,
                               Bf16* out, int first, int rows) {
    __shared__ float sums[8];
    const int i = blockIdx.x, c = blockIdx.y, tid = threadIdx.x;
    const int row = i / rows * B + first + i % rows;
    float* r = stack + (size_t) (row * hc + c) * H;
    const float gain = injection ? 2.0f * sigmoid(injection[row * hc + c] / hc) : 0.0f;
    float v[H / 256], sum = 0.0f;
#pragma unroll
    for (int k = 0; k < H / 256; ++k) {
        const int col = tid + 256 * k;
        v[k] = r[col];
        if (injection) {
            v[k] = fmaf(block_out[row * H + col], gain, v[k]);
            r[col] = v[k];
        }
        sum = fmaf(v[k], v[k], sum);
    }
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (tid % 32 == 0) sums[tid / 32] = sum;
    __syncthreads();
    sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) sum += sums[k];
    const float inv = rsqrtf(sum / H + 1e-6f);
#pragma unroll
    for (int k = 0; k < H / 256; ++k) {
        const int col = tid + 256 * k;
        out[(size_t) (i * hc + c) * H + col] = __float2bfloat16_rn(v[k] * weight[c * H + col] * inv);
    }
}

// Eight channels of the down projection (then of the injection) for 16 draft rows.
__global__ void hc_down_kernel(const Bf16* __restrict__ w, const Bf16* __restrict__ x, Bf16* __restrict__ low,
                               float* __restrict__ injection, int first, int rows, int all) {
    __shared__ float2 part[kWarps][2][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int channel = blockIdx.x * 8, row0 = blockIdx.y * 16;
    constexpr int in = hc * H, chunks = in / (32 * kWarps);
    float acc[4] = {};
    const Bf16* const wr = w + (size_t) (channel + g) * in + warp * chunks * 32 + 8 * t;
    auto input = [&](int r, int i) {
        return r < all ? __ldg(reinterpret_cast<const uint4*>(x + (size_t) r * in + (warp * chunks + i) * 32 + 8 * t))
                       : make_uint4(0, 0, 0, 0);
    };
#pragma unroll 4
    for (int i = 0; i < chunks; ++i) {
        const uint4 a = input(row0 + g, i), b = input(row0 + g + 8, i);
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(wr + 32 * i));
        mma(acc, a.x, b.x, a.y, b.y, v.x, v.y);
        mma(acc, a.z, b.z, a.w, b.w, v.z, v.w);
    }
    part[warp][0][lane] = make_float2(acc[0], acc[1]);
    part[warp][1][lane] = make_float2(acc[2], acc[3]);
    __syncthreads();
    if (threadIdx.x >= 64) return;
    float2 sum = {};
#pragma unroll
    for (int i = 0; i < kWarps; ++i) {
        sum.x += part[i][warp][lane].x;
        sum.y += part[i][warp][lane].y;
    }
    const int i = row0 + 8 * warp + g;
    if (i >= all) return;
    if (channel < rank) {
        auto silu = [](float v) { return __float2bfloat16_rn(v * sigmoid(v)); };
        low[i * rank + channel + 2 * t] = silu(sum.x / hc);
        low[i * rank + channel + 2 * t + 1] = silu(sum.y / hc);
    } else if (t < hc / 2) {
        float* own = injection + (i / rows * B + first + i % rows) * hc + 2 * t;
        own[0] = sum.x;
        own[1] = sum.y;
    }
}

// Eight columns of the mixed output for 16 draft rows: the four streams' up projections gate the streams.
__global__ void hc_mix_kernel(const Bf16* __restrict__ w, const Bf16* __restrict__ low, const Bf16* __restrict__ x,
                              Bf16* __restrict__ out, int all) {
    static_assert(rank == 32 * kWarps);
    __shared__ float2 part[kWarps][hc][2][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int col = blockIdx.x * 8, row0 = blockIdx.y * 16, k = warp * 32 + 8 * t;
    auto input = [&](int r) {
        return r < all ? __ldg(reinterpret_cast<const uint4*>(low + r * rank + k)) : make_uint4(0, 0, 0, 0);
    };
    const uint4 a = input(row0 + g), b = input(row0 + g + 8);
#pragma unroll
    for (int c = 0; c < hc; ++c) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(w + (size_t) (c * H + col + g) * rank + k));
        float acc[4] = {};
        mma(acc, a.x, b.x, a.y, b.y, v.x, v.y);
        mma(acc, a.z, b.z, a.w, b.w, v.z, v.w);
        part[warp][c][0][lane] = make_float2(acc[0], acc[1]);
        part[warp][c][1][lane] = make_float2(acc[2], acc[3]);
    }
    __syncthreads();
    if (threadIdx.x >= 64) return;
    const int r = row0 + 8 * warp + g;
    if (r >= all) return;
    float2 mixed = {};
#pragma unroll
    for (int c = 0; c < hc; ++c) {
        float2 sum = {};
#pragma unroll
        for (int i = 0; i < kWarps; ++i) {
            sum.x += part[i][c][warp][lane].x;
            sum.y += part[i][c][warp][lane].y;
        }
        const Bf16* stream = x + (size_t) (r * hc + c) * H + col + 2 * t;
        mixed.x += float(stream[0]) * sigmoid(sum.x);
        mixed.y += float(stream[1]) * sigmoid(sum.y);
    }
    out[(size_t) r * H + col + 2 * t] = __float2bfloat16_rn(mixed.x / hc);
    out[(size_t) r * H + col + 2 * t + 1] = __float2bfloat16_rn(mixed.y / hc);
}
}  // namespace

void project_wide_q4(const void* w, const uint16_t* x, uint16_t* y, int rows, int n_out, int n_in, cudaStream_t s) {
    need(rows >= 1 && rows <= wide_rows && n_in % 256 == 0 && n_out > 0, "invalid wide Q4_K projection");
    auto* out = reinterpret_cast<Bf16*>(y);
    if (n_out > 4096) launch<Q4, 2, false>(w, x, out, rows, n_out, n_in, n_out, nullptr, s);
    else launch<Q4, 1, false>(w, x, out, rows, n_out, n_in, n_out, nullptr, s);
}

void swiglu_wide_q4(const void* gate_up, const uint16_t* x, uint16_t* y, int rows, int width, int n_in, cudaStream_t s) {
    need(rows >= 1 && rows <= wide_rows && n_in % 256 == 0 && width % 16 == 0, "invalid wide SwiGLU projection");
    launch<Q4, 2, true>(gate_up, x, reinterpret_cast<Bf16*>(y), rows, 2 * width, n_in, width, nullptr, s);
}

void head_wide_q6(const void* w, const int32_t* map, const uint16_t* x, float* y, int rows, int n_out, int n_in, int stride,
                  cudaStream_t s) {
    need(rows >= 1 && rows <= wide_rows && n_in % 256 == 0 && n_out > 0, "invalid wide Q6_K head");
    // the tiles decide how many warps share ten blocks, and so the sum's order: the same for any number of rows
    if (rows <= 16 || n_in == 2560) launch<Q6, 1, false>(w, x, y, rows, n_out, n_in, stride, map, s);
    else launch<Q6, 2, false>(w, x, y, rows, n_out, n_in, stride, map, s);
}

void hc_read_wide(const HcRead& a, int blocks, cudaStream_t s) {
    const int all = blocks * a.rows;
    auto* xn = reinterpret_cast<Bf16*>(a.xn);
    auto* low = reinterpret_cast<Bf16*>(a.low);
    hc_norm_kernel<<<dim3(all, hc), 256, 0, s>>>(a.stack, a.block_out, a.previous, a.norm, xn, a.first, a.rows);
    hc_down_kernel<<<dim3((rank + (a.inject ? 8 : 0)) / 8, (all + 15) / 16), kThreads, 0, s>>>(
        reinterpret_cast<const Bf16*>(a.down), xn, low, a.inject, a.first, a.rows, all);
    hc_mix_kernel<<<dim3(H / 8, (all + 15) / 16), kThreads, 0, s>>>(reinterpret_cast<const Bf16*>(a.up), low, xn,
                                                                    reinterpret_cast<Bf16*>(a.out), all);
}
}  // namespace qwada::core::dflash2
