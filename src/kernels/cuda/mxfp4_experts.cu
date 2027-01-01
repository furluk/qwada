// src/kernels/cuda/mxfp4_experts.cu - see include/qwada/kernels/mxfp4_experts.hpp.
//
// The doubled E2M1 values are integers up to 12, so a block's product with a q8_1 block is an exact int8 dot product
// times the two scales. A block of threads copies its weight rows and its entries' activations to shared memory first: a
// group's activations are read once a block instead of once a row.
#include "qwada/kernels/mxfp4_experts.hpp"

#include "qwada/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace qwada::kernels {
namespace {

struct Q81 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "q8_1 block");

constexpr int kBlk = 17;        // bytes of a block of 32 values
constexpr int kWarps = 8;
constexpr int kUpRows = 4;      // up rows a warp
constexpr int kMaxFF = 4096;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mxfp4 experts: ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ void copy16(void* smem, const void* global) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"((uint32_t) __cvta_generic_to_shared(smem)), "l"(global));
}
__device__ __forceinline__ void copy_wait() {
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Half the E8M0 scale 2^(e - 127) (the codes are doubled), subnormal at e = 0.
__device__ __forceinline__ float half_scale(uint32_t e) { return __uint_as_float(e < 2u ? 0x00200000u << e : (e - 1u) << 23); }

struct Half {   // half a block: values 4 i .. 4 i + 7 and 16 more
    int lo0, lo1, hi0, hi1;
    float d;
};

__device__ __forceinline__ int dp4(int a, int b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// Four E2M1 codes (the low nibble of each byte) as their doubled values, int8. The magnitudes 0, 1, 2, 3, 4, 6, 8, 12 are a
// byte lookup by the low three bits; the negation keeps every borrow inside its byte.
__device__ __forceinline__ int codes4(uint32_t n) {
    const uint32_t m = n & 0x07070707u;
    const uint32_t v = __byte_perm(0x03020100u, 0x0c080604u, (m & 0x7u) | (m >> 4 & 0x70u) | (m >> 8 & 0x700u) | (m >> 12 & 0x7000u));
    const uint32_t mask = ((n >> 3) & 0x01010101u) * 0xffu;
    const uint32_t minus = (0x80808080u - v) ^ 0x80808080u;
    return (int) ((v & ~mask) | (minus & mask));
}

__device__ __forceinline__ Half load_half(const uint8_t* codes, uint32_t e, int half) {
    const uint32_t* q = reinterpret_cast<const uint32_t*>(codes) + 2 * half;
    const uint32_t q0 = q[0], q1 = q[1];
    Half r;
    r.lo0 = codes4(q0);
    r.lo1 = codes4(q1);
    r.hi0 = codes4(q0 >> 4);
    r.hi1 = codes4(q1 >> 4);
    r.d = half_scale(e);
    return r;
}

__device__ __forceinline__ float dot_half(const Half& w, const Q81* x, int half) {
    const int* q = reinterpret_cast<const int*>(x->qs) + 2 * half;
    int s = dp4(w.lo0, q[0], 0);
    s = dp4(w.lo1, q[1], s);
    s = dp4(w.hi0, q[4], s);
    s = dp4(w.hi1, q[5], s);
    return (w.d * __low2float(x->ds)) * (float) s;
}

// A row of `blocks` blocks against n of the NC staged activations: lane l takes half l & 1 of blocks l / 2 + 16 i. The scales of
// its blocks b .. b + 3 lie at scales + 4 b.
template <int NC>
__device__ __forceinline__ void row_dot(const uint8_t* codes, const uint8_t* scales, const Q81* xs, int blocks, int n, int lane, float (&s)[NC]) {
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.f;
    for (int b = lane >> 1; b < blocks; b += 16) {
        const Half w = load_half(codes + 16 * b, scales[(b >> 2) * 16 + (b & 3)], lane & 1);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < n) s[c] += dot_half(w, xs + c * blocks + b, lane & 1);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < n) s[c] = warp_sum(s[c]);
}

// A unit of 32 up rows of one group's blob (qwada/kernels/cpu/mxfp4_avx2.hpp), four rows a warp.
template <int NC>
__global__ void __launch_bounds__(kWarps * 32) up_kernel(const unsigned long long* __restrict__ grp_up,
                                                         const int32_t* __restrict__ grp_start,
                                                         const int32_t* __restrict__ n_groups,
                                                         const int32_t* __restrict__ ent_tok, const Q81* __restrict__ xq,
                                                         int n_ff, float* __restrict__ up) {
    constexpr int kBlocks = 24, kSteps = kBlocks / 4, kRow = kBlocks * 16, kWarpCodes = kUpRows * kRow / 16, kEnt = kBlocks * 36;
    constexpr int kScales = kWarps * kUpRows * kBlocks, kUnit = 17 * kScales;
    __shared__ __align__(16) uint8_t sw[kUnit];
    __shared__ __align__(16) uint8_t sx[NC * kEnt];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, ng = *n_groups;
    const int r0 = warp * kUpRows;   // in the unit
    uint8_t *codes = sw + r0 * kRow, *scales = sw + 16 * kScales + warp * kSteps * 16;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        __syncthreads();
        const uint8_t* src = reinterpret_cast<const uint8_t*>(grp_up[g]) + (size_t) blockIdx.x * kUnit;
        for (int u = lane; u < kWarpCodes + kSteps; u += 32) {
            if (u < kWarpCodes) {   // to [row][block]
                const int step = u / (kUpRows * 4), row = u / 4 % kUpRows, b = u % 4;
                copy16(codes + row * kRow + (step * 4 + b) * 16, src + kScales + ((step * kWarps * kUpRows + r0 + row) * 4 + b) * 16);
            } else {                // to [step][row][block]
                const int step = u - kWarpCodes;
                copy16(scales + step * 16, src + (step * kWarps * kUpRows + r0) * 4);
            }
        }
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += NC) {
            const int n = min(NC, e1 - e);
            if (e != e0) __syncthreads();   // every warp is done with the entries before
            for (int u = threadIdx.x; u < n * kEnt / 16; u += kWarps * 32) {
                const int c = u / (kEnt / 16), k = u % (kEnt / 16);
                copy16(sx + 16 * u, reinterpret_cast<const uint8_t*>(xq + (size_t) ent_tok[e + c] * kBlocks) + 16 * k);
            }
            copy_wait();
            __syncthreads();
#pragma unroll
            for (int i = 0; i < kUpRows; ++i) {
                float s[NC];
                row_dot<NC>(codes + i * kRow, scales + 4 * i, reinterpret_cast<const Q81*>(sx), kBlocks, n, lane, s);
                if (lane < n) {
#pragma unroll
                    for (int c = 0; c < NC; ++c)
                        if (c == lane) up[(size_t) (e + c) * n_ff + blockIdx.x * (kWarps * kUpRows) + r0 + i] = s[c];
                }
            }
        }
    }
}

// The activation of the live entries and its q8_1 blocks: a warp a block of 32 values.
__global__ void act_kernel(const float* __restrict__ up, const int32_t* __restrict__ grp_start,
                           const int32_t* __restrict__ n_groups, int blocks, float cap, Q81* __restrict__ hq) {
    const int64_t n = (int64_t) grp_start[*n_groups] * blocks;
    const int lane = threadIdx.x & 31;
    const int64_t per = blockDim.x / 32;
    for (int64_t b = (int64_t) blockIdx.x * per + (threadIdx.x >> 5); b < n; b += gridDim.x * per) {
        const float t = fmaxf(cap * tanhf(up[b * 32 + lane] / cap), 0.0f), v = t * t;
        float amax = v, sum = v;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float d = q8_1_finite(amax / 127.0f);
        hq[b].qs[lane] = q8_1_quant(v, d, amax);
        if (lane == 0) hq[b].ds = q8_1_ds(d, sum);
    }
}

__device__ __forceinline__ void copy16_l2(void* smem, const void* global) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((uint32_t) __cvta_generic_to_shared(smem)), "l"(global));
}
__device__ __forceinline__ void copy_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void copy_wait_group() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

__device__ __forceinline__ int dp4u(uint32_t a, int b, int c) {
    int r;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
// Four codes of two rows, a byte a column (the first row's in the low nibbles), as their doubled values plus 12.
__device__ __forceinline__ void codes_of_two(uint32_t y, uint32_t& first, uint32_t& second) {
    const uint32_t x = y ^ 0x88888888u;
    const auto four = [](uint32_t p, uint32_t m) {   // a set sign bit reads 0 from these tables
        uint32_t a, c;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(a) : "r"(0x0F0E0D0Cu), "r"(0x18141210u), "r"(p));
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(c) : "r"(0x090A0B0Cu), "r"(0x00040608u), "r"(m));
        return a | c;
    };
    const uint32_t lo = four(y, x), hi = four(y >> 16, x >> 16);
    first = __byte_perm(lo, hi, 0x6420u);
    second = __byte_perm(lo, hi, 0x7531u);
}

// 64 down rows of one group's blob by columns (qwada/kernels/cpu/mxfp4_cols.hpp), kStepBlocks blocks of 32 columns a step. A
// warp has the eight rows of a word; its lanes and the order of its sums are row_dot's.
constexpr int kStepBlocks = 16, kStepCodes = kStepBlocks * 32 * 32, kStepBytes = kStepCodes + kStepBlocks * 64;
template <int NC>
__global__ void __launch_bounds__(256) down_kernel(const unsigned long long* __restrict__ grp_down,
                                                           const int32_t* __restrict__ grp_start,
                                                           const int32_t* __restrict__ n_groups,
                                                           const int32_t* __restrict__ ent_dst, const Q81* __restrict__ hq,
                                                           Mxfp4ExpertLayout L, float* __restrict__ out) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int blocks = L.n_ff / 32, steps = blocks / kStepBlocks, ent = blocks * 36, ng = *n_groups;
    const int lane = threadIdx.x & 31, b = lane >> 1, h = lane & 1, g8 = threadIdx.x >> 5, side = blockIdx.x & 1;
    const size_t unit = (size_t) blocks * 128 + (size_t) L.n_ff * 64;
    uint8_t* sx = smem + 2 * kStepBytes;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        if (!grp_down[g]) continue;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(grp_down[g]) + (blockIdx.x >> 1) * unit;
        // A column whose hidden values are all zero stays away: whatever its place holds adds 0.
        const auto load = [&](int i, int n) {
            uint8_t* to = smem + (i & 1) * kStepBytes;
            for (int u = threadIdx.x; u < kStepBytes / 16; u += 256) {
                if (u < kStepCodes / 16) {
                    const int col = u >> 1, x = u & 1;
                    const uint8_t* at = sx + (i * kStepBlocks + (col >> 5)) * 36 + 4 + (col & 31);
                    int any = 0;
                    for (int c = 0; c < n; ++c) any |= at[c * ent];
                    if (any == 0) continue;
                    copy16_l2(to + (((col & 31) * 2 + x) * kStepBlocks + (col >> 5)) * 16,
                              src + (size_t) blocks * 128 + (size_t) (i * kStepBlocks * 32 + col) * 64 + 32 * side + 16 * x);
                } else {
                    const int s = u - kStepCodes / 16;
                    copy16_l2(to + kStepCodes + 16 * s, src + (size_t) (i * kStepBlocks + (s >> 2)) * 128 + 64 * side + 16 * (s & 3));
                }
            }
        };
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += NC) {
            const int n = min(NC, e1 - e);
            __syncthreads();
            const uint8_t* hs = reinterpret_cast<const uint8_t*>(hq) + (size_t) e * ent;
            for (int u = threadIdx.x; u < n * ent / 16; u += 256) copy16_l2(sx + 16 * u, hs + 16 * u);
            copy_wait();
            __syncthreads();
            load(0, n);
            copy_commit();
            float s[8][NC] = {};
            for (int i = 0; i < steps; ++i) {
                if (i + 1 < steps) load(i + 1, n);
                copy_commit();
                copy_wait_group<1>();
                __syncthreads();
                const uint8_t* part = smem + (i & 1) * kStepBytes;
                const uint8_t* scale = part + kStepCodes + 64 * b + 32 * (g8 >> 2) + 4 * (g8 & 3);
                const uint8_t* codes = part + (((8 * h) * 2 + (g8 >> 2)) * kStepBlocks + b) * 16 + 4 * (g8 & 3);
                const Q81* x = reinterpret_cast<const Q81*>(sx) + i * kStepBlocks + b;
                int a[NC][4], t[8][NC];   // columns 8 h + {0, 4, 16, 20} ..
                float ds[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c >= n) break;
                    const Q81* xc = x + c * blocks;
                    const int* q = reinterpret_cast<const int*>(xc->qs) + 2 * h;
                    a[c][0] = q[0], a[c][1] = q[1], a[c][2] = q[4], a[c][3] = q[5];
                    ds[c] = __low2float(xc->ds);
                    int bias = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) bias = dp4(0x0c0c0c0c, a[c][k], bias);
#pragma unroll
                    for (int r = 0; r < 8; ++r) t[r][c] = -bias;
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t w[4];
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        w[c] = *reinterpret_cast<const uint32_t*>(codes + ((k >> 1) * 16 + (k & 1) * 4 + c) * 2 * kStepBlocks * 16);
#pragma unroll
                    for (int two = 0; two < 2; ++two) {
                        const uint32_t sel = two == 0 ? 0x5140u : 0x7362u;
                        const uint32_t p = __byte_perm(w[0], w[1], sel), q = __byte_perm(w[2], w[3], sel);
#pragma unroll
                        for (int m = 0; m < 2; ++m) {
                            uint32_t v[2];
                            codes_of_two(__byte_perm(p, q, m == 0 ? 0x5410u : 0x7632u), v[0], v[1]);
#pragma unroll
                            for (int c = 0; c < NC; ++c) {
                                if (c >= n) break;
                                t[4 * two + 2 * m][c] = dp4u(v[0], a[c][k], t[4 * two + 2 * m][c]);
                                t[4 * two + 2 * m + 1][c] = dp4u(v[1], a[c][k], t[4 * two + 2 * m + 1][c]);
                            }
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float d = half_scale(scale[16 * (r & 1) + (r >> 1)]);
#pragma unroll
                    for (int c = 0; c < NC; ++c)
                        if (c < n) s[r][c] += (d * ds[c]) * (float) t[r][c];
                }
                __syncthreads();   // the step's place is free for the load after the next
            }
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c >= n) break;
                    const float v = warp_sum(s[r][c]);
                    const int row = 64 * blockIdx.x + 32 * (r >> 2) + 16 * (r & 1) + 8 * (r >> 1 & 1) + g8;
                    if (((c * 8 + r) & 31) == lane) out[(size_t) ent_dst[e + c] * L.n_embd + row] = v;
                }
        }
    }
}

template <int NC>
void launch_down(const Mxfp4ExpertLayout& L, const unsigned long long* grp_down, const int32_t* grp_start, const int32_t* n_groups,
                         const int32_t* ent_dst, const Q81* hq, float* out, unsigned gy, cudaStream_t s) {
    constexpr int kMostSmem = 2 * kStepBytes + NC * kMaxFF / 32 * 36;
    static const bool roomy = cudaFuncSetAttribute(down_kernel<NC>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMostSmem) == cudaSuccess;
    if (!roomy) throw std::runtime_error("mxfp4 experts: the down rows' shared memory");
    const size_t smem = 2 * kStepBytes + (size_t) NC * L.n_ff / 32 * 36;
    down_kernel<NC><<<dim3((unsigned) (L.n_embd / 64), gy), 256, smem, s>>>(grp_down, grp_start, n_groups, ent_dst, hq, L, out);
    check("down");
}

template <int NC>
void launch_up(const Mxfp4ExpertLayout& L, const unsigned long long* grp_up, const int32_t* grp_start, const int32_t* n_groups,
               const int32_t* ent_tok, int64_t entries, const Q81* xq, float* up, Q81* hq, unsigned gy, cudaStream_t s) {
    const int blocks = L.n_ff / 32;
    up_kernel<NC><<<dim3((unsigned) (L.n_ff / (kWarps * kUpRows)), gy), kWarps * 32, 0, s>>>(grp_up, grp_start, n_groups, ent_tok,
                                                                                            xq, L.n_ff, up);
    check("up");
    act_kernel<<<(unsigned) std::min<int64_t>((entries * blocks + 7) / 8, 2048), 256, 0, s>>>(up, grp_start, n_groups, blocks,
                                                                                              L.cap, hq);
    check("activation");
}

unsigned grid(int64_t grid_groups, int64_t cap_groups) { return (unsigned) (grid_groups > 0 ? std::min(grid_groups, cap_groups) : cap_groups); }

}  // namespace

Mxfp4ExpertLayout mxfp4_expert_layout(int n_embd, int n_ff, float cap) {
    if (n_embd != 768 || n_ff <= 0 || n_ff % 512 || n_ff > kMaxFF || !(cap > 0.0f))
        throw std::invalid_argument("MXFP4 experts: a shape without a kernel");
    Mxfp4ExpertLayout L;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    L.cap = cap;
    L.up_row = (size_t) n_embd / 32 * kBlk;
    L.down_off = (size_t) n_ff * L.up_row;
    L.bytes = L.down_off + (size_t) n_embd * (n_ff / 32 * kBlk);
    return L;
}

size_t mxfp4_expert_scratch_bytes(const Mxfp4ExpertLayout& L, int64_t cap_entries) {
    return (size_t) cap_entries * ((size_t) L.n_ff * sizeof(float) + (size_t) L.n_ff / 32 * sizeof(Q81));
}

const void* mxfp4_expert_hidden(const Mxfp4ExpertLayout& L, int64_t cap_entries, const void* scratch) {
    return static_cast<const float*>(scratch) + (size_t) cap_entries * L.n_ff;
}

void mxfp4_expert_up(const Mxfp4ExpertLayout& L, const unsigned long long* grp_up, const int32_t* grp_start, const int32_t* n_groups,
                     const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, int group_entries, const void* x_q8_1,
                     void* scratch, void* stream, int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    float* up = static_cast<float*>(scratch);
    Q81* hq = reinterpret_cast<Q81*>(up + (size_t) cap_entries * L.n_ff);
    const auto* xq = static_cast<const Q81*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const unsigned gy = grid(grid_groups, cap_groups);
    if (group_entries == 1) launch_up<1>(L, grp_up, grp_start, n_groups, ent_tok, cap_entries, xq, up, hq, gy, s);
    else if (group_entries <= 4) launch_up<4>(L, grp_up, grp_start, n_groups, ent_tok, cap_entries, xq, up, hq, gy, s);
    else launch_up<8>(L, grp_up, grp_start, n_groups, ent_tok, cap_entries, xq, up, hq, gy, s);
}

void mxfp4_expert_down(const Mxfp4ExpertLayout& L, const unsigned long long* grp_down, const int32_t* grp_start, const int32_t* n_groups,
                       const int32_t* ent_dst, int64_t cap_groups, int64_t cap_entries, int group_entries, const void* scratch,
                       float* out, void* stream, int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    const auto* hq = static_cast<const Q81*>(mxfp4_expert_hidden(L, cap_entries, scratch));
    const auto s = static_cast<cudaStream_t>(stream);
    const unsigned gy = grid(grid_groups, cap_groups);
    if (group_entries == 1) launch_down<1>(L, grp_down, grp_start, n_groups, ent_dst, hq, out, gy, s);
    else if (group_entries <= 4) launch_down<4>(L, grp_down, grp_start, n_groups, ent_dst, hq, out, gy, s);
    else launch_down<8>(L, grp_down, grp_start, n_groups, ent_dst, hq, out, gy, s);
}

}  // namespace qwada::kernels
