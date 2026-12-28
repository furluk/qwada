// src/kernels/cuda/mxfp4_experts.cu - see include/qwada/kernels/mxfp4_experts.hpp.
//
// The doubled E2M1 values are integers up to 12, so a block's product with a q8_1 block is an exact int8 dot product
// times the two scales. A block of threads copies its weight rows and its entries' activations to shared memory first:
// the 17-byte blocks are then read unaligned from there, and a group's activations once a block instead of once a row.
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

__device__ __forceinline__ Half load_half(const uint8_t* row, int blk, int half) {
    const int at = blk * kBlk, p = at + 1 + 8 * half;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(row + (p & ~3));
    const uint32_t sh = (uint32_t) (p & 3) * 8u;
    const uint32_t w0 = w[0], w1 = w[1], w2 = sh ? w[2] : 0u;
    const uint32_t q0 = __funnelshift_r(w0, w1, sh), q1 = __funnelshift_r(w1, w2, sh);
    Half r;
    r.lo0 = codes4(q0);
    r.lo1 = codes4(q1);
    r.hi0 = codes4(q0 >> 4);
    r.hi1 = codes4(q1 >> 4);
    r.d = half_scale(row[at]);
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

// A row of `blocks` blocks against n of the NC staged activations: lane l takes half l & 1 of blocks l / 2 + 16 i.
template <int NC>
__device__ __forceinline__ void row_dot(const uint8_t* row, const Q81* xs, int blocks, int n, int lane, float (&s)[NC]) {
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.f;
    for (int b = lane >> 1; b < blocks; b += 16) {
        const Half w = load_half(row, b, lane & 1);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c < n) s[c] += dot_half(w, xs + c * blocks + b, lane & 1);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c < n) s[c] = warp_sum(s[c]);
}

// kWarps kUpRows up rows of one group's blob: a warp's four rows are a whole number of 16-byte copies.
template <int NC>
__global__ void __launch_bounds__(kWarps * 32) up_kernel(const unsigned long long* __restrict__ grp_up,
                                                         const int32_t* __restrict__ grp_start,
                                                         const int32_t* __restrict__ n_groups,
                                                         const int32_t* __restrict__ ent_tok, const Q81* __restrict__ xq,
                                                         int n_ff, float* __restrict__ up) {
    constexpr int kBlocks = 24, kRow = kBlocks * kBlk, kWarpBytes = kUpRows * kRow, kEnt = kBlocks * 36;
    __shared__ __align__(16) uint8_t sw[kWarps * kWarpBytes];
    __shared__ __align__(16) uint8_t sx[NC * kEnt];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, ng = *n_groups;
    const int r0 = ((int) blockIdx.x * kWarps + warp) * kUpRows;
    uint8_t* mine = sw + warp * kWarpBytes;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        __syncthreads();
        const uint8_t* src = reinterpret_cast<const uint8_t*>(grp_up[g]) + (size_t) r0 * kRow;
        for (int u = lane; u < kWarpBytes / 16; u += 32) copy16(mine + 16 * u, src + 16 * u);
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
                row_dot<NC>(mine + i * kRow, reinterpret_cast<const Q81*>(sx), kBlocks, n, lane, s);
                if (lane < n) {
#pragma unroll
                    for (int c = 0; c < NC; ++c)
                        if (c == lane) up[(size_t) (e + c) * n_ff + r0 + i] = s[c];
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

// kWarps down rows of one group's blob, a warp a row.
template <int NC>
__global__ void __launch_bounds__(kWarps * 32) down_kernel(const unsigned long long* __restrict__ grp_down,
                                                           const int32_t* __restrict__ grp_start,
                                                           const int32_t* __restrict__ n_groups,
                                                           const int32_t* __restrict__ ent_dst, const Q81* __restrict__ hq,
                                                           Mxfp4ExpertLayout L, float* __restrict__ out) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int blocks = L.n_ff / 32, row = blocks * kBlk, ent = blocks * 36;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, ng = *n_groups;
    const int r = (int) blockIdx.x * kWarps + warp;
    uint8_t* mine = smem + warp * row;
    uint8_t* sx = smem + kWarps * row;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        if (!grp_down[g]) continue;
        __syncthreads();
        const uint8_t* src = reinterpret_cast<const uint8_t*>(grp_down[g]) + (size_t) r * row;
        for (int u = lane; u < row / 16; u += 32) copy16(mine + 16 * u, src + 16 * u);
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += NC) {
            const int n = min(NC, e1 - e);
            if (e != e0) __syncthreads();
            const uint8_t* hs = reinterpret_cast<const uint8_t*>(hq) + (size_t) e * ent;
            for (int u = threadIdx.x; u < n * ent / 16; u += kWarps * 32) copy16(sx + 16 * u, hs + 16 * u);
            copy_wait();
            __syncthreads();
            float s[NC];
            row_dot<NC>(mine, reinterpret_cast<const Q81*>(sx), blocks, n, lane, s);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < n && c == lane) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
        }
    }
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

template <int NC>
void launch_down(const Mxfp4ExpertLayout& L, const unsigned long long* grp_down, const int32_t* grp_start, const int32_t* n_groups,
                 const int32_t* ent_dst, const Q81* hq, float* out, unsigned gy, cudaStream_t s) {
    const int blocks = L.n_ff / 32;
    constexpr int kMostSmem = kMaxFF / 32 * (kWarps * kBlk + NC * 36);
    static const bool roomy = cudaFuncSetAttribute(down_kernel<NC>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMostSmem) == cudaSuccess;
    if (!roomy) throw std::runtime_error("mxfp4 experts: the down rows' shared memory");
    const size_t smem = (size_t) blocks * (kWarps * kBlk + NC * 36);
    down_kernel<NC><<<dim3((unsigned) (L.n_embd / kWarps), gy), kWarps * 32, smem, s>>>(grp_down, grp_start, n_groups, ent_dst,
                                                                                        hq, L, out);
    check("down");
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
    L.down_row = (size_t) n_ff / 32 * kBlk;
    L.down_off = (size_t) n_ff * L.up_row;
    L.bytes = L.down_off + (size_t) n_embd * L.down_row;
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
