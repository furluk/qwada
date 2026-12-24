// src/models/qwen4exp/kernels/qsa_select.cu - see include/qwada/models/qwen4exp/kernels/qsa_select.hpp.
#include <cstdlib>
#include <cstring>
#include "qwada/models/qwen4exp/kernels/qsa_select.hpp"
#include "qwada/models/qwen4exp/kernels/qsa_two_pass.hpp"
#include "qwada/models/qwen4exp/kernels/qsa_seg.hpp"
#include "qwada/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "qwada/log.hpp"

namespace qwada::kernels {
namespace {

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;
constexpr int SCORE_WARPS = 8;
constexpr int TOPK_T = 256;

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_kernel(const float* __restrict__ pooled,
                                                                        const float* __restrict__ dead,
                                                                        const float* __restrict__ q_idx,
                                                                        const int32_t* __restrict__ steps,
                                                                        int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
    if (b > n_bid || b >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float* key = (b == n_bid) ? dead : pooled + b * IDX_DIM;
    const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (b == n_bid && n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + b] = score;
    }
}

// listed (nullable): a query with listed[qi] >= 0 has its ids from qsa_two_pass_topk's list kernel and is skipped here
// (also in the register and wide kernels).
__global__ void __launch_bounds__(TOPK_T) block_topk_kernel(const float* __restrict__ scores,
                                                            const int32_t* __restrict__ steps, int64_t max_blocks,
                                                            int64_t cap, int32_t* __restrict__ ids,
                                                            const int* __restrict__ listed) {
    __shared__ int hist[256];
    __shared__ int s_a[TOPK_T], s_b[TOPK_T];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    if (listed != nullptr && listed[qi] >= 0) return;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x;
    if (n_kv <= width) {                               // everything is selected: the identity, ascending
        for (int64_t j = t; j < n_kv; j += TOPK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;                      // blocks 0..n_bid, the last possibly empty
    const int64_t per = (nb + TOPK_T - 1) / TOPK_T;
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    // ---- radix select: the largest key thr with (cells with key >= thr) >= width, 8 bits at a time
    uint32_t prefix = 0;
    int above = 0;                                     // cells strictly above the digits fixed so far
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TOPK_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = b0; b < b1; ++b) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], w);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= width) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;          // cells equal to thr that fit, lowest index first
    // ---- per-thread counts of cells above and at the threshold, then their exclusive prefixes
    int gt = 0, eq = 0;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    __syncthreads();
    if (t == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < TOPK_T; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag; s_b[i] = ae;
            ag += g; ae += e;
        }
    }
    __syncthreads();
    const int64_t eq_before = s_b[t];
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    __syncthreads();
    s_a[t] = sel;
    __syncthreads();
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < TOPK_T; ++i) { const int c = s_a[i]; s_a[i] = a; a += c; }
    }
    __syncthreads();
    int64_t wpos = s_a[t];
    int64_t eq_left = my_eq;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}


// ---- QSA select on tensor cores the block scores of many queries are one GEMM,
// rows (query, indexer head) x columns (blocks), K = 128, with relu per head summed. 3xTF32 (each operand split
// into a TF32 hi and lo part, hi*hi + hi*lo + lo*hi) keeps FP32-level accuracy; the summation order differs from
// the warp kernel, so a score can move in its last bits and a near-tie can select differently (not bitwise).
// Blocks < n_bid only; the tail block n_bid (the `dead` key, +1e9) is scored by the warp kernel's own code.
constexpr int TC_QT = 16;                 // queries per CTA (one m16 tile per indexer head)
constexpr int TC_NB = 32;                 // blocks per tile (4 warps x n8)
constexpr int TC_ITER = 4;                // tiles per CTA (the query tile is loaded once)
constexpr int TC_QS = IDX_HEADS * IDX_DIM + 4;   // query row stride in floats
constexpr int TC_KS = IDX_DIM + 4;               // key row stride

__device__ __forceinline__ uint32_t tf32_hi(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void mma_tf32(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__global__ void __launch_bounds__(128) block_scores_tc_kernel(const float* __restrict__ pooled,
                                                              const float* __restrict__ q_idx,
                                                              const int32_t* __restrict__ steps, int64_t nq,
                                                              int64_t max_blocks, int64_t reach,
                                                              float* __restrict__ out) {
    extern __shared__ __align__(16) float sm[];
    float* sQ = sm;                                   // [TC_QT][TC_QS]
    float* sK = sm + TC_QT * TC_QS;                   // [TC_NB][TC_KS]
    __shared__ int s_nbid[TC_QT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.y * TC_QT;
    for (int i = t; i < TC_QT * IDX_HEADS * IDX_DIM / 4; i += 128) {
        const int r = i / (IDX_HEADS * IDX_DIM / 4), c = i % (IDX_HEADS * IDX_DIM / 4);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + r < nq) v = reinterpret_cast<const float4*>(q_idx + (q0 + r) * IDX_HEADS * IDX_DIM)[c];
        *reinterpret_cast<float4*>(sQ + r * TC_QS + c * 4) = v;
    }
    if (t < TC_QT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    int lo_nbid = 0x7fffffff, hi_nbid = 0;
    __syncthreads();
    for (int i = 0; i < TC_QT; ++i) {
        if (q0 + i >= nq) break;
        lo_nbid = min(lo_nbid, s_nbid[i]);
        hi_nbid = max(hi_nbid, s_nbid[i]);
    }
    for (int it = 0; it < TC_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.x * TC_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;      // blocks >= every query's n_bid: nothing to score
        __syncthreads();                              // the previous tile's reads are done
        for (int i = t; i < TC_NB * IDX_DIM / 4; i += 128) {
            const int r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < hi_nbid) v = reinterpret_cast<const float4*>(pooled + (b0 + r) * IDX_DIM)[c];
            *reinterpret_cast<float4*>(sK + r * TC_KS + c * 4) = v;
        }
        __syncthreads();
        float acc[IDX_HEADS][4];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
        const float* kr = sK + (warp * 8 + gid) * TC_KS;
#pragma unroll 4
        for (int k0 = 0; k0 < IDX_DIM; k0 += 8) {
            const float kx0 = kr[k0 + tig], kx1 = kr[k0 + tig + 4];
            uint32_t bh[2], bl[2];
            bh[0] = tf32_hi(kx0);
            bh[1] = tf32_hi(kx1);
            bl[0] = tf32_hi(kx0 - __uint_as_float(bh[0]));
            bl[1] = tf32_hi(kx1 - __uint_as_float(bh[1]));
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float* qa = sQ + h * IDX_DIM + k0 + tig;
                const float x0 = qa[gid * TC_QS], x1 = qa[(gid + 8) * TC_QS];
                const float x2 = qa[gid * TC_QS + 4], x3 = qa[(gid + 8) * TC_QS + 4];
                uint32_t ah[4], al[4];
                ah[0] = tf32_hi(x0); ah[1] = tf32_hi(x1); ah[2] = tf32_hi(x2); ah[3] = tf32_hi(x3);
                al[0] = tf32_hi(x0 - __uint_as_float(ah[0]));
                al[1] = tf32_hi(x1 - __uint_as_float(ah[1]));
                al[2] = tf32_hi(x2 - __uint_as_float(ah[2]));
                al[3] = tf32_hi(x3 - __uint_as_float(ah[3]));
                mma_tf32(acc[h], al, bh);
                mma_tf32(acc[h], ah, bl);
                mma_tf32(acc[h], ah, bh);
            }
        }
        // relu per head, heads added in order (as the warp kernel), written where the block completed for the query
        const int64_t bc = b0 + warp * 8 + 2 * tig;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int qr = gid + half * 8;
            const int64_t qi = q0 + qr;
            if (qi >= nq) continue;
            const int nb = s_nbid[qr];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int64_t b = bc + j;
                if (b >= nb || b >= max_blocks) continue;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc[h][half * 2 + j];
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
}


// the tail block n_bid of each query: exactly block_scores_kernel's arithmetic for that block
__global__ void __launch_bounds__(32) block_scores_tail_kernel(const float* __restrict__ dead,
                                                               const float* __restrict__ q_idx,
                                                               const int32_t* __restrict__ steps,
                                                               int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    if (n_bid >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + n_bid] = score;
    }
}

// ---- the same top-k with each query's keys read once: 1,024 threads hold up to TK_PER consecutive blocks' keys in
// registers (contexts up to 4 * 1024 * TK_PER cells), per-warp histograms, block-wide scans. The selection rule is
// block_topk_kernel's (radix threshold, ties to the lowest index, cells ascending): identical ids.
constexpr int TK_T = 1024;
constexpr int TK_PER = 33;

template <int NW = TK_T / 32>   // the CTA's warps
__device__ __forceinline__ int block_excl_scan(int v, int* s_warp, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < NW ? s_warp[lane] : 0;
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;               // exclusive per warp
        if (lane == 31) s_warp[32] = z;     // total
    }
    __syncthreads();
    const int r = s_warp[warp] + x - v;
    total = s_warp[32];
    __syncthreads();
    return r;
}

// Called by warp zero after the per-warp histograms have been folded into one.
__device__ __forceinline__ void choose_topk_digit(const int* bins, int64_t width, int above,
                                                  int& digit, int& above_digit) {
    const int lane = threadIdx.x & 31;
    // the largest digit d with above + (bins over d) + hist[d] >= width (0 if none), as a warp scan:
    // lane l holds bins 8l..8l+7
    int h[8], loc = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { h[i] = bins[lane * 8 + i]; loc += h[i]; }
    int sfx = loc;                            // inclusive sum over lanes >= this one
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_down_sync(0xffffffffu, sfx, o);
        if (lane + o < 32) sfx += y;
    }
    int cum = above + sfx - loc;              // above plus the bins over this lane's
    int d = -1, ca = 0;
#pragma unroll
    for (int i = 7; i >= 0; --i) {
        if (d < 0 && cum + h[i] >= width) { d = lane * 8 + i; ca = cum; }
        cum += h[i];
    }
    const unsigned hit = __ballot_sync(0xffffffffu, d >= 0);
    if (hit) {
        const int src = 31 - __clz(hit);      // the highest lane with a hit holds the largest digit
        d = __shfl_sync(0xffffffffu, d, src);
        ca = __shfl_sync(0xffffffffu, ca, src);
    } else {
        d = 0;
        ca = above + sfx - h[0];                  // read on lane 0: every bin over 0
    }
    if (lane == 0) { digit = d; above_digit = ca; }
}

template <int PER>
__global__ void __launch_bounds__(TK_T) block_topk_reg_kernel(const float* __restrict__ scores,
                                                              const int32_t* __restrict__ steps, int64_t max_blocks,
                                                              int64_t cap, int32_t* __restrict__ ids,
                                                              const int* __restrict__ listed) {
    __shared__ int hist[TK_T / 32][256];
    __shared__ int s_warp[33];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    if (listed != nullptr && listed[qi] >= 0) return;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;       // <= PER (the caller checks)
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    uint32_t key[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) key[j] = (b0 + j < b1) ? order_key(sc[b0 + j]) : 0u;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int64_t b = b0 + j;
            if (b >= b1) break;
            const int w = weight(b);
            if (w == 0) continue;
            if ((key[j] & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(key[j] >> shift) & 255], w);
        }
        __syncthreads();
        if (t < 256) {                                // fold the warps' histograms into warp 0's
            int s = 0;
#pragma unroll
            for (int w2 = 0; w2 < TK_T / 32; ++w2) s += hist[w2][t];
            hist[0][t] = s;
        }
        __syncthreads();
        if (warp == 0) choose_topk_digit(hist[0], width, above, s_digit, s_above);
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;
    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) gt += w;
        else if (key[j] == thr) eq += w;
    }
    int tot;
    const int eq_before = block_excl_scan(eq, s_warp, tot);
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    int64_t wpos = block_excl_scan(sel, s_warp, tot);
    int64_t eq_left = my_eq;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (key[j] == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}

// ---- a query with more blocks than the register kernel holds (contexts past 4 * 1024 * TK_PER cells): the register
// kernel's threads, per-warp histograms and warp scans, with each key read from memory again on every pass.  A
// histogram has no order, so on the four radix passes thread t reads blocks t, t + 1024, ...: a warp reads 32
// neighbours at a time.  The cells are emitted ascending in the order (warp, row, lane): warp w holds the `per` rows
// of 32 consecutive blocks from block w * 32 * per.  block_topk_kernel's selection rule (radix threshold, ties to the
// lowest index): identical ids.
constexpr int WIDE_U = 8;
__global__ void __launch_bounds__(TK_T) block_topk_wide_kernel(const float* __restrict__ scores,
                                                               const int32_t* __restrict__ steps, int64_t max_blocks,
                                                               int64_t cap, int32_t* __restrict__ ids,
                                                               const int* __restrict__ listed) {
    __shared__ int hist[TK_T / 32][256];
    __shared__ int s_gt[TK_T / 32], s_eq[TK_T / 32];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    if (listed != nullptr && listed[qi] >= 0) return;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;       // rows of 32 blocks per warp
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t r = t; r < nb; r += (int64_t) TK_T * WIDE_U) {   // WIDE_U reads in flight, then their adds
            uint32_t k[WIDE_U];
            int w[WIDE_U];
#pragma unroll
            for (int u = 0; u < WIDE_U; ++u) {
                const int64_t b = r + (int64_t) u * TK_T;
                w[u] = b < nb ? weight(b) : 0;
                k[u] = w[u] != 0 ? order_key(sc[b]) : 0u;
            }
#pragma unroll
            for (int u = 0; u < WIDE_U; ++u)
                if (w[u] != 0 && (k[u] & hi_mask) == (prefix & hi_mask))
                    atomicAdd(&hist[warp][(k[u] >> shift) & 255], w[u]);
        }
        __syncthreads();
        if (t < 256) {                                // fold the warps' histograms into warp 0's
            int sum = 0;
            for (int w2 = 0; w2 < TK_T / 32; ++w2) sum += hist[w2][t];
            hist[0][t] = sum;
        }
        __syncthreads();
        if (warp == 0) choose_topk_digit(hist[0], width, above, s_digit, s_above);
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int) (width - above);      // cells equal to thr that fit, lowest index first
    const int64_t w0 = (int64_t) warp * 32 * per;
    int gt = 0, eq = 0;
    for (int64_t b = w0 + lane; b < nb && b < w0 + 32 * per; b += 32) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) { s_gt[warp] = gt; s_eq[warp] = eq; }
    __syncthreads();
    if (t == 0) {                                     // per warp: the selected cells and the tied cells before it
        int eb = 0, sb = 0;
        for (int w2 = 0; w2 < TK_T / 32; ++w2) {
            const int g2 = s_gt[w2], e2 = s_eq[w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_gt[w2] = sb;
            s_eq[w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    __syncthreads();
    int run_sel = s_gt[warp], run_eq = s_eq[warp];
    for (int64_t r0 = w0; r0 < nb && r0 < w0 + 32 * per; r0 += 32) {
        const int64_t b = r0 + lane;
        const int w = b < nb ? weight(b) : 0;
        const uint32_t k = w ? order_key(sc[b]) : 0u;
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
        if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;   // a row without a selected block
        int pe = my_eq;                               // tied cells up to and with this lane
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) (b * R + c);
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
}


// ---- a decode window's call on a device without thread-block clusters: a cooperative grid sized by the capacity, of
// which a query uses the fewest CTAs whose slices hold its blocks, each slice in registers (block_topk_reg_kernel's
// per-thread layout inside it).  Each radix pass: a CTA adds its histogram's nonzero bins to the query's histogram in
// the scratch, the query's CTAs meet at a barrier, and every CTA picks the digit from the totals (the same digit
// everywhere).  Then each CTA posts its cells above and at the threshold; after a second barrier a CTA's first output
// position is the cells above the threshold before it plus min(eq_budget, the tied cells before it) - the reference's
// per-thread clamp, telescoped.  A query that one CTA holds needs neither the scratch nor a barrier.  The selection
// rule is block_topk_kernel's: identical ids.  The cooperative launch keeps every CTA resident, so the barriers cannot
// wait on a CTA that never runs.  The scratch is left as found (histograms zero, barrier counts zero).
constexpr int CO_T = 512;                       // threads per CTA
constexpr int CO_PER = 16;                      // blocks per thread: a CTA holds CO_T * CO_PER
constexpr int CO_MAXG = 256;                    // CTAs per query the scratch has counts for
constexpr int CO_MAXQ = 16;                     // queries per call the scratch holds

struct CoopQuery {
    int hist[4][256];                           // a pass's totals over the query's CTAs
    int cnt[CO_MAXG][2];                        // per CTA: cells above the threshold, cells at it
    unsigned bar_count, bar_gen;
    unsigned pad[30];
};

// the query's CTAs: their writes before it are visible to all of them after it (the CTA barrier, then one thread's fence
// and arrival)
__device__ __forceinline__ void coop_barrier(CoopQuery* cq, unsigned n_cta) {
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned* gen = &cq->bar_gen;
        const unsigned g0 = *gen;
        __threadfence();
        if (atomicAdd(&cq->bar_count, 1u) == n_cta - 1) {
            atomicExch(&cq->bar_count, 0u);
            __threadfence();
            atomicAdd(&cq->bar_gen, 1u);
        } else {
            while (*gen == g0) __nanosleep(32);
        }
        __threadfence();
    }
    __syncthreads();
}

__global__ void __launch_bounds__(CO_T) block_topk_coop_kernel(const float* __restrict__ scores,
                                                               const int32_t* __restrict__ steps, int64_t max_blocks,
                                                               int64_t cap, int32_t* __restrict__ ids,
                                                               CoopQuery* __restrict__ scratch) {
    __shared__ int hist[CO_T / 32][256];
    __shared__ int s_warp[33];
    __shared__ int s_digit, s_above, s_gt_before, s_eq_before;
    const int64_t qi = blockIdx.y;
    const unsigned n_cta = gridDim.x, c = blockIdx.x;
    CoopQuery* cq = scratch + qi;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {                                // the identity, ascending: every CTA of the query returns here
        for (int64_t j = (int64_t) c * CO_T + t; j < n_kv; j += (int64_t) n_cta * CO_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    // the query's CTAs: <= n_cta, which the host sizes by max_blocks
    const unsigned n_use = (unsigned) ((nb + (int64_t) CO_T * CO_PER - 1) / ((int64_t) CO_T * CO_PER));
    if (c >= n_use) return;
    const bool multi = n_use > 1;
    const int64_t slice = (nb + n_use - 1) / n_use;    // <= CO_T * CO_PER
    const int64_t s0 = (int64_t) c * slice, s1 = s0 + slice < nb ? s0 + slice : nb;
    const int64_t per = (slice + CO_T - 1) / CO_T;     // <= CO_PER
    const int64_t b0 = s0 + (int64_t) t * per, b1 = b0 + per < s1 ? b0 + per : s1;
    uint32_t key[CO_PER];
#pragma unroll
    for (int j = 0; j < CO_PER; ++j) key[j] = (b0 + j < b1) ? order_key(sc[b0 + j]) : 0u;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    uint32_t prefix = 0;
    int above = 0;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
        for (int j = 0; j < CO_PER; ++j) {
            const int64_t b = b0 + j;
            if (b >= b1) break;
            const int w = weight(b);
            if (w == 0) continue;
            if ((key[j] & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(key[j] >> shift) & 255], w);
        }
        __syncthreads();
        if (t < 256) {
            int sum = 0;
#pragma unroll
            for (int w2 = 0; w2 < CO_T / 32; ++w2) sum += hist[w2][t];
            if (!multi) hist[0][t] = sum;
            else if (sum != 0) atomicAdd(&cq->hist[pass][t], sum);
        }
        if (multi) {
            coop_barrier(cq, n_use);
            if (t < 256) hist[0][t] = __ldcg(&cq->hist[pass][t]);
        }
        __syncthreads();
        if (warp == 0) choose_topk_digit(hist[0], width, above, s_digit, s_above);
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;           // cells equal to thr that fit, lowest index first
    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < CO_PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) gt += w;
        else if (key[j] == thr) eq += w;
    }
    int gt_cta, eq_cta;
    const int gt_local = block_excl_scan<CO_T / 32>(gt, s_warp, gt_cta);
    const int eq_local = block_excl_scan<CO_T / 32>(eq, s_warp, eq_cta);
    if (multi) {
        if (t == 0) { cq->cnt[c][0] = gt_cta; cq->cnt[c][1] = eq_cta; }
        coop_barrier(cq, n_use);
        if (warp == 0) {                               // the cells above and at the threshold in the CTAs before this one
            int g = 0, e = 0;
            for (unsigned j = (unsigned) lane; j < c; j += 32) { g += __ldcg(&cq->cnt[j][0]); e += __ldcg(&cq->cnt[j][1]); }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) { g += __shfl_xor_sync(0xffffffffu, g, o); e += __shfl_xor_sync(0xffffffffu, e, o); }
            if (lane == 0) { s_gt_before = g; s_eq_before = e; }
        }
        if (c == 0)                                    // every CTA has read the histograms: zero them for the next call
            for (int i = t; i < 4 * 256; i += CO_T) (&cq->hist[0][0])[i] = 0;
    } else if (t == 0) {
        s_gt_before = s_eq_before = 0;
    }
    __syncthreads();
    const int64_t eq_before = (int64_t) s_eq_before + eq_local;
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int64_t eq_taken_before = eq_budget < eq_before ? eq_budget : eq_before;   // tied cells written before
    int64_t wpos = (int64_t) s_gt_before + gt_local + eq_taken_before;
    int64_t eq_left = my_eq;
#pragma unroll
    for (int j = 0; j < CO_PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) {
            for (int k = 0; k < w; ++k) out[wpos++] = (int32_t) (b * R + k);
        } else if (key[j] == thr) {
            for (int k = 0; k < w && eq_left > 0; ++k, --eq_left) out[wpos++] = (int32_t) (b * R + k);
        }
    }
}

// The cooperative top-k for a decode window, when the device can run it and the scratch is there; false launches nothing.
bool topk_coop_launch(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                      const QsaShapes& s, int32_t* ids, void* scratch, void* stream) {
    if (scratch == nullptr || nq > CO_MAXQ || s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s))
        return false;
    const int64_t n_cta = (max_blocks + (int64_t) CO_T * CO_PER - 1) / ((int64_t) CO_T * CO_PER);
    if (n_cta > CO_MAXG) return false;
    static int resident_of[64] = {};                   // CTAs the device holds at once (-1: no cooperative launch)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (resident_of[dev] == 0) {
        int coop = 0, sms = 0, per_sm = 0;
        cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, block_topk_coop_kernel, CO_T, 0);
        cudaGetLastError();
        resident_of[dev] = coop != 0 && sms > 0 && per_sm > 0 ? sms * per_sm : -1;
    }
    if (n_cta * nq > resident_of[dev]) return false;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3((unsigned) n_cta, (unsigned) nq);
    cfg.blockDim = dim3(CO_T);
    cfg.stream = (cudaStream_t) stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeCooperative;
    at[0].val.cooperative = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, block_topk_coop_kernel, scores, steps, max_blocks, cap, ids,
                                             (CoopQuery*) scratch);
    if (e != cudaSuccess) { qwada::log::error("qwada", "qsa_block_topk coop: %s", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

// Most queries a decode window scores in one call.
constexpr int MQ = 8;

// Block scores over rows of different sequences: row qi reads its slot's pooled / dead. The queries and the per-row
// counts are staged once; per (block, row) the arithmetic and its order are block_scores_kernel's.
constexpr int MQS = kQsaSegMaxRows;
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_seg_kernel(QsaSegTable tab,
                                                                            const float* __restrict__ q_idx,
                                                                            const int32_t* __restrict__ steps, int nq,
                                                                            int64_t max_blocks, float* __restrict__ out,
                                                                            int skip_identity) {
    __shared__ __align__(16) float qs[MQS * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nkv[MQS], s_nbid[MQS];
    __shared__ const float* s_pooled[MQS];
    __shared__ const float* s_dead[MQS];
    pdl_launch_dependents();
    pdl_wait();
    if (skip_identity) {
        bool all = true;
        for (int q = 0; q < nq; ++q) all = all && steps[q * kStepCount + kStepNKv] <= steps[q * kStepCount + kStepWidth];
        if (all) return;
    }
    if (threadIdx.x < nq) {
        const QsaSegSlot& sl = tab.slots[tab.rows[threadIdx.x].slot];
        s_nkv[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNKv];
        s_nbid[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNBid];
        s_pooled[threadIdx.x] = sl.pooled;
        s_dead[threadIdx.x] = sl.dead;
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;
    for (int i = threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += blockDim.x) qs[i] = q_idx[i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5); b <= top && b < max_blocks; b += wstride) {
        for (int qi = 0; qi < nq; ++qi) {
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const float4 k4 = *reinterpret_cast<const float4*>((b == n_bid ? s_dead[qi] : s_pooled[qi] + b * IDX_DIM) + lane * 4);
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
                float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                score += d > 0.0f ? d : 0.0f;
            }
            if (lane == 0) {
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

// The four heads' dot products summed across the warp with the xor butterfly's pairing (16, 8, 4, 2, 1), but transposed so
// that each exchange moves only the values the partner keeps: the sums are the butterfly's bit for bit (an add commutes).
// Lane 0 returns the relu-sum over the heads in head order.
__device__ __forceinline__ float heads_score(float a0, float a1, float a2, float a3, int lane) {
    const bool hi = (lane & 16) != 0, b = (lane & 8) != 0;
    const float r0 = __shfl_xor_sync(0xffffffffu, hi ? a0 : a2, 16);
    const float r1 = __shfl_xor_sync(0xffffffffu, hi ? a1 : a3, 16);
    const float e0 = (hi ? a2 : a0) + r0, e1 = (hi ? a3 : a1) + r1;
    const float r2 = __shfl_xor_sync(0xffffffffu, b ? e0 : e1, 8);
    float f = (b ? e1 : e0) + r2;
    f += __shfl_xor_sync(0xffffffffu, f, 4);
    f += __shfl_xor_sync(0xffffffffu, f, 2);
    f += __shfl_xor_sync(0xffffffffu, f, 1);
    const float r = f > 0.0f ? f : 0.0f;
    const float g1 = __shfl_sync(0xffffffffu, r, 8), g2 = __shfl_sync(0xffffffffu, r, 16),
                g3 = __shfl_sync(0xffffffffu, r, 24);
    return ((r + g1) + g2) + g3;
}

// Block scores with the queries in registers (a lane holds its four dims of every head and query), so a CTA stages
// nothing and needs no barrier, and the next block's key row is loaded before the current one is scored. Per (block,
// query) the sums are block_scores_kernel's bit for bit. NQ is the register capacity: CTA row y takes the call's queries
// [y NQ, y NQ + NQ), so a launch of gridDim.y rows scores up to gridDim.y NQ queries.
template <int NQ>
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_rg_kernel(const float* __restrict__ pooled,
                                                                           const float* __restrict__ dead,
                                                                           const float* __restrict__ q_idx,
                                                                           const int32_t* __restrict__ steps, int nq,
                                                                           int64_t max_blocks, float* __restrict__ out,
                                                                           int skip_identity) {
    pdl_launch_dependents();
    pdl_wait();
    if (skip_identity) {
        bool all = true;
        for (int q = 0; q < nq; ++q) all = all && steps[q * kStepCount + kStepNKv] <= steps[q * kStepCount + kStepWidth];
        if (all) return;
    }
    {   // this CTA row's queries
        const int q0 = (int) blockIdx.y * NQ;
        if (q0 >= nq) return;
        q_idx += (size_t) q0 * IDX_HEADS * IDX_DIM;
        steps += (size_t) q0 * kStepCount;
        out += (size_t) q0 * max_blocks;
        nq = nq - q0 < NQ ? nq - q0 : NQ;
    }
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) {
        const int64_t nb = steps[q * kStepCount + kStepNBid];
        top = nb > top ? nb : top;
    }
    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
    const int64_t lim = top < max_blocks - 1 ? top : max_blocks - 1;
    if (b > lim) return;
    float4 kp = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
    int64_t nbid[NQ], nkv[NQ];
    float4 qr[NQ][IDX_HEADS];
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) {
        const int qc = qi < nq ? qi : nq - 1;
        nbid[qi] = qi < nq ? steps[qc * kStepCount + kStepNBid] : -1;
        nkv[qi] = steps[qc * kStepCount + kStepNKv];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
            qr[qi][h] = *reinterpret_cast<const float4*>(q_idx + (qc * IDX_HEADS + h) * IDX_DIM + lane * 4);
    }
    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    for (; b <= lim; b += wstride) {
        const float4 cur = kp;
        if (b + wstride <= lim) kp = *reinterpret_cast<const float4*>(pooled + (b + wstride) * IDX_DIM + lane * 4);
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            if (b > nbid[qi]) continue;
            const float4 k4 = (b == nbid[qi]) ? kd : cur;
            float dd[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = qr[qi][h];
                dd[h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            }
            float score = heads_score(dd[0], dd[1], dd[2], dd[3], lane);
            if (lane == 0) {
                if (b == nbid[qi] && nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

// ---- the decode top-k on a thread-block cluster (needs thread-block clusters).  One CTA per query (block_topk_reg_kernel, or
// block_topk_kernel above 33,792 blocks: a --max-context over ~135K) makes four radix passes and two scans over up to
// 65,538 blocks on ONE SM while the rest of the GPU idles - a decode window has 1-5 queries.  Here a cluster of CL_N
// CTAs shares a query: CTA r holds the keys of blocks [r * per, (r + 1) * per) in shared memory, builds the digit
// histogram of its keys, and the CTAs total the histograms by a reduce-scatter in distributed shared memory (below), so all
// of them take the same digit. The emit pass needs each CTA's cells above / at the threshold: sent the same way, then
// each CTA offsets its own by the ranks before it.
// The one-CTA kernels' digit search is serial too: one thread over 256 bins per pass.
//
// IDENTICAL IDS, by construction rather than by luck: the threshold thr (the width-th largest key, cells counted with
// their weights) and `above` (cells with a larger key) are pure functions of the multiset of (key, weight) - integer
// histograms, summed in any order - and the digit rule is block_topk_kernel's, written as a scan (the largest digit d
// whose cells at or above it reach `need`; 0 when none). The cells emitted are then fixed: every cell of a block with
// key > thr, and the first eq_budget = width - above cells at thr in ascending order (a block at thr may be cut),
// written in ascending cell order. Position of a thread's first cell = (cells above thr before it) + min(cells at thr
// before it, eq_budget): the telescoped sum of the reference's per-thread clamp. NaN keys are 0 (order_key) as there.
//
// Synchronisation: one barrier.cluster arrive at entry (after the CTA's mbarriers are initialised), waited before the first
// remote store. After that CTAs talk only through st.async stores that add their bytes to the receiver's mbarrier, one
// mbarrier per exchange and each used once, so no cluster barrier or fence is needed. A CTA may exit once it has waited
// for every exchange it receives; the stores it sent are complete by then at their receivers.
constexpr int CL_N = 8;        // CTAs per query (the portable cluster size)
constexpr int CL_T = 1024;     // threads per CTA
constexpr int CL_MAXQ = 16;    // larger calls (prefill sub-batches) fill the GPU with one CTA per query already
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define SEL_CLUSTER 1
#else
#define SEL_CLUSTER 0   // an older target's code is a trap; qsa_block_topk_cluster never launches it there
#endif

#if SEL_CLUSTER
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ unsigned cl_rank() {
    unsigned r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
}
// exclusive block scan of a 64-bit value over CL_T threads; `total` = the CTA's sum
__device__ __forceinline__ unsigned long long cl_excl_scan64(unsigned long long v, unsigned long long* s_warp,
                                                             unsigned long long& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned long long x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned long long y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        const unsigned long long w = s_warp[lane];
        unsigned long long z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned long long y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;
        if (lane == 31) s_warp[32] = z;
    }
    __syncthreads();
    total = s_warp[32];
    return s_warp[warp] + x - v;
}
#endif

#if SEL_CLUSTER
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t a, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(a), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t a) {   // phase 0 of a barrier used once
    asm volatile(
        "{\n .reg .pred P1;\n LAB_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n @P1 bra DONE;\n bra LAB_WAIT;\n DONE:\n}\n" ::"r"(a)
        : "memory");
}
__device__ __forceinline__ uint32_t cl_map32(uint32_t a, unsigned rank) {   // a in CTA `rank`'s shared memory
    uint32_t o;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(o) : "r"(a), "r"(rank));
    return o;
}
// stores into another CTA's shared memory that add their bytes to that CTA's mbarrier
__device__ __forceinline__ void st_async4(uint32_t dst, int4 v, uint32_t dst_bar) {
    asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n" ::"r"(dst),
                 "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(dst_bar)
                 : "memory");
}
__device__ __forceinline__ void st_async1(uint32_t dst, int v, uint32_t dst_bar) {
    asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n" ::"r"(dst), "r"(v), "r"(dst_bar)
                 : "memory");
}
__device__ __forceinline__ void st_async2(uint32_t dst, unsigned long long v, uint32_t dst_bar) {
    asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n" ::"r"(dst),
                 "r"((uint32_t) v), "r"((uint32_t) (v >> 32)), "r"(dst_bar)
                 : "memory");
}
#endif

// The top-k of block_topk_kernel on a thread-block cluster, the radix passes exchanged as a reduce-scatter. Each pass: a CTA sends bins
// [32 o, 32 o + 32) of its histogram to CTA o as 16-bit counts; CTA o totals them and sends its slice total to every CTA;
// all see which slice holds the threshold digit, whose owner finds the digit and sends it (with the cells above it) to
// every CTA. The stores land on the receiver's mbarrier, so there is no cluster barrier or release fence per pass. Needs
// a CTA's cell count under 65,536 (the host checks).
// grid (CL_N, nq), cluster (CL_N, 1, 1), CL_T threads, dynamic shared memory: ceil(max_blocks / CL_N) keys
__global__ void __launch_bounds__(CL_T) block_topk_cluster_kernel(const float* __restrict__ scores,
                                                                  const int32_t* __restrict__ steps, int64_t max_blocks,
                                                                  int64_t cap, int32_t* __restrict__ ids) {
#if SEL_CLUSTER
    extern __shared__ uint32_t keys[];                  // this CTA's blocks' keys
    __shared__ __align__(16) uint32_t hin[4][CL_N][16];   // per pass and sender: its counts for this CTA's 32 bins, 16 bits each
    __shared__ int stot[4][CL_N];                        // per pass: each CTA's slice total
    __shared__ __align__(8) int sdig[4][2];              // per pass: the threshold digit, the cells above it in this level
    __shared__ __align__(8) unsigned long long mbar[13];  // per pass: slices, totals, digit; then the cell counts
    __shared__ __align__(16) int hloc[2][256];          // this CTA's histogram
    __shared__ unsigned long long cnt[CL_N];            // per rank: its cells above thr (low 32 bits) and at it (high)
    __shared__ unsigned long long s_warp[33];
    __shared__ uint32_t s_prefix;
    __shared__ int s_above;
    const unsigned rank = cl_rank();
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (t == 0) {
        for (int i = 0; i < 13; ++i) mbar_init(smem_u32(&mbar[i]), 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        for (int i = 0; i < 4; ++i) {
            mbar_expect(smem_u32(&mbar[3 * i]), CL_N * 64);
            mbar_expect(smem_u32(&mbar[3 * i + 1]), CL_N * 4);
            mbar_expect(smem_u32(&mbar[3 * i + 2]), 8);
        }
        mbar_expect(smem_u32(&mbar[12]), CL_N * 8);
    }
    cl_arrive();                                        // phase 0: this CTA runs and its barriers exist
    pdl_launch_dependents();
    pdl_wait();
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    if (n_kv <= width) {                                // the identity, split over the cluster; no remote access
        for (int64_t j = (int64_t) rank * CL_T + t; j < n_kv; j += (int64_t) CL_N * CL_T) out[j] = (int32_t) j;
        return;
    }
    // the tail block n_bid weighs its cells (0..3); with none it is not a candidate (the reference skips w == 0)
    const int wtail = (int) (n_kv - n_bid * R);
    const int64_t nbe = n_bid + (wtail > 0 ? 1 : 0);
    const int64_t per = (nbe + CL_N - 1) / CL_N;       // <= ceil(max_blocks / CL_N), the keys the host sized
    const int64_t lo = (int64_t) rank * per < nbe ? (int64_t) rank * per : nbe;
    const int64_t hi = lo + per < nbe ? lo + per : nbe;
    const int n = (int) (hi - lo);
    const int tail_i = (wtail > 0 && n_bid >= lo && n_bid < hi) ? (int) (n_bid - lo) : -1;
    const float* sc = scores + qi * max_blocks + lo;
    for (int i = t; i < n; i += CL_T) keys[i] = order_key(sc[i]);
    for (int i = t; i < 2 * 256; i += CL_T) (&hloc[0][0])[i] = 0;
    __syncthreads();
    uint32_t prefix = 0;
    int above = 0;                                      // cells strictly above the digits fixed so far
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const uint32_t hmask = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
        int* hl = hloc[pass & 1];
        // warp-aggregated: the scores share their top bits, so plain atomics would queue on a few bins
        for (int i0 = 0; i0 < n; i0 += CL_T) {
            const int i = i0 + t;
            int bin = -1;
            if (i < n) {
                const uint32_t k = keys[i];
                if ((k & hmask) == prefix) bin = (int) ((k >> shift) & 255);
            }
            const unsigned same = __match_any_sync(0xffffffffu, bin);
            if (bin >= 0 && lane == __ffs(same) - 1) atomicAdd(&hl[bin], __popc(same) * R);
            if (bin >= 0 && i == tail_i) atomicAdd(&hl[bin], wtail - R);
        }
        __syncthreads();
        if (pass == 0) cl_wait();                       // phase 0 done: every CTA's shared memory is there
        for (int i = t; i < 256; i += CL_T) hloc[(pass + 1) & 1][i] = 0;
        if (warp == 0) {
            // reduce-scatter: this CTA's 32 bins [32 o, 32 o + 32) go to CTA o as 16-bit counts, 4 int4 stores each
            {
                const int dst = lane >> 2, c = lane & 3;
                const int* h = hl + dst * 32 + c * 8;
                int4 v;
                v.x = (int) ((uint32_t) h[0] | ((uint32_t) h[1] << 16));
                v.y = (int) ((uint32_t) h[2] | ((uint32_t) h[3] << 16));
                v.z = (int) ((uint32_t) h[4] | ((uint32_t) h[5] << 16));
                v.w = (int) ((uint32_t) h[6] | ((uint32_t) h[7] << 16));
                st_async4(cl_map32(smem_u32(reinterpret_cast<int4*>(&hin[pass][rank][0]) + c), (unsigned) dst), v,
                          cl_map32(smem_u32(&mbar[3 * pass]), (unsigned) dst));
            }
            mbar_wait(smem_u32(&mbar[3 * pass]));
            // this CTA owns bins 32 rank .. 32 rank + 31: lane j totals bin 32 rank + j over the senders
            int tj = 0;
#pragma unroll
            for (int r = 0; r < CL_N; ++r) tj += (int) ((hin[pass][r][lane >> 1] >> ((lane & 1) * 16)) & 0xffffu);
            int stotal = tj;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) stotal += __shfl_xor_sync(0xffffffffu, stotal, o);
            if (lane < CL_N)
                st_async1(cl_map32(smem_u32(&stot[pass][rank]), (unsigned) lane), stotal,
                          cl_map32(smem_u32(&mbar[3 * pass + 1]), (unsigned) lane));
            mbar_wait(smem_u32(&mbar[3 * pass + 1]));
            // the slice holding the need-th cell from the top (slice 7 is the top bins)
            const int need = (int) width - above;
            const int sv = lane < CL_N ? stot[pass][CL_N - 1 - lane] : 0;
            int incl = sv;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += y;
            }
            const int excl = incl - sv;
            const unsigned hit = __ballot_sync(0xffffffffu, lane < CL_N && excl < need && incl >= need);
            // no hit cannot happen (the cells total n_kv > width); the reference would then take digit 0
            const int who = hit ? __ffs(hit) - 1 : CL_N - 1;
            const int owner = CL_N - 1 - who;
            const int excl_s = __shfl_sync(0xffffffffu, excl, who);
            if ((int) rank == owner) {
                // within the slice: bin j of the slice, from the top
                const int needc = need - excl_s;
                int x = tj;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = __shfl_down_sync(0xffffffffu, x, o);
                    if (lane + o < 32) x += y;
                }
                const int ex = x - tj;
                const unsigned h2 = __ballot_sync(0xffffffffu, ex < needc && x >= needc);
                const int w2 = h2 ? __ffs(h2) - 1 : 0;
                const int dig = 32 * owner + w2;
                const int add = excl_s + __shfl_sync(0xffffffffu, ex, w2);
                if (lane < CL_N)
                    st_async2(cl_map32(smem_u32(&sdig[pass][0]), (unsigned) lane),
                              (unsigned long long) (uint32_t) dig | ((unsigned long long) (uint32_t) add << 32),
                              cl_map32(smem_u32(&mbar[3 * pass + 2]), (unsigned) lane));
            }
            mbar_wait(smem_u32(&mbar[3 * pass + 2]));
            if (lane == 0) {
                s_prefix = prefix | ((uint32_t) sdig[pass][0] << shift);
                s_above = above + sdig[pass][1];
            }
        }
        __syncthreads();
        prefix = s_prefix;
        above = s_above;
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;           // cells at thr that fit, lowest index first
    // each thread a contiguous run of the CTA's keys; an odd run length keeps the shared reads conflict-free
    int seg = (n + CL_T - 1) / CL_T;
    if ((seg & 1) == 0 && seg > 0) ++seg;
    const int s0 = t * seg < n ? t * seg : n, s1 = s0 + seg < n ? s0 + seg : n;
    uint32_t gt = 0, eq = 0;
    for (int i = s0; i < s1; ++i) {
        const uint32_t k = keys[i], w = i == tail_i ? (uint32_t) wtail : (uint32_t) R;
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    unsigned long long cta;
    const unsigned long long before =
        cl_excl_scan64((unsigned long long) gt | ((unsigned long long) eq << 32), s_warp, cta);
    if (t < CL_N) st_async2(cl_map32(smem_u32(&cnt[rank]), (unsigned) t), cta, cl_map32(smem_u32(&mbar[12]), (unsigned) t));
    mbar_wait(smem_u32(&mbar[12]));
    int64_t gt_off = 0, eq_off = 0;
    for (unsigned r = 0; r < rank; ++r) {
        gt_off += (int64_t) (cnt[r] & 0xffffffffu);
        eq_off += (int64_t) (cnt[r] >> 32);
    }
    const int64_t eq_before = eq_off + (int64_t) (before >> 32);
    int64_t wpos = gt_off + (int64_t) (before & 0xffffffffu) + (eq_before < eq_budget ? eq_before : eq_budget);
    int64_t eq_left = eq_budget - eq_before;
    if (eq_left < 0) eq_left = 0;
    for (int i = s0; i < s1; ++i) {
        const uint32_t k = keys[i];
        const int w = i == tail_i ? wtail : R;
        const int64_t b = lo + i;
        if (k > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
#else
    (void) scores; (void) steps; (void) max_blocks; (void) cap; (void) ids;
    __trap();
#endif
}
}  // namespace

void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                      bool skip_identity) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535) {
        qwada::log::error("qwada", "qsa_block_scores: unsupported indexer geometry");
        std::exit(1);
    }
    // a block past a query's n_bid returns at once: the grid need only reach the batch's largest n_bid (C-1)
    if (nq <= MQ && active_blocks <= 0) {   // no active count: decode (captured or not) and prefill's pooled16
        static int grid_of[64] = {};   // two CTAs per multiprocessor
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); dev = 0; }
        if (grid_of[dev] == 0) {
            int sms = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            grid_of[dev] = 2 * (sms > 0 ? sms : 64);
        }
        const dim3 g((unsigned) grid_of[dev]);
        if (nq <= 2)
            launch_pdl(block_scores_rg_kernel<2>, g, dim3(SCORE_WARPS * 32), 0, (cudaStream_t) stream, pooled, dead, q_idx,
                       steps, (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
        else if (nq <= 4)
            launch_pdl(block_scores_rg_kernel<4>, g, dim3(SCORE_WARPS * 32), 0, (cudaStream_t) stream, pooled, dead, q_idx,
                       steps, (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
        else {   // rows of four queries side by side, the grid's CTAs split between them; a later row's key reads
                 // mostly hit L2
            const unsigned rows = (unsigned) ((nq + 3) / 4);
            launch_pdl(block_scores_rg_kernel<4>, dim3(g.x / rows > 0 ? g.x / rows : 1u, rows), dim3(SCORE_WARPS * 32), 0,
                       (cudaStream_t) stream, pooled, dead, q_idx, steps, (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { qwada::log::error("qwada", "qsa_block_scores rg: %s", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const dim3 grid((unsigned) ((reach + SCORE_WARPS - 1) / SCORE_WARPS), (unsigned) nq);
    block_scores_kernel<<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, dead, q_idx, steps, max_blocks,
                                                                              scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { qwada::log::error("qwada", "qsa_block_scores: %s", cudaGetErrorString(e)); std::exit(1); }
}

void qsa_block_scores_seg(const QsaSegTable& t, const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                          const QsaShapes& s, float* scores, void* stream, bool skip_identity) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > MQS || t.n_rows < nq) {
        qwada::log::error("qwada", "qsa_block_scores_seg: unsupported indexer geometry or row count");
        std::exit(1);
    }
    launch_pdl(block_scores_seg_kernel, dim3(256), dim3(SCORE_WARPS * 32), 0, (cudaStream_t) stream, t, q_idx, steps,
               (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { qwada::log::error("qwada", "qsa_block_scores_seg: %s", cudaGetErrorString(e)); std::exit(1); }
}

namespace {
// This card runs block_scores_tc_kernel: TF32 MMA needs a recent card (an older one keeps the warp kernel), and the
// kernel's shared memory is opted in per device (a layer split runs it on several).
bool tc_device_ok() {
    static int cc_major[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (cc_major[dev] == 0) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cc_major[dev] = major;
    }
    if (cc_major[dev] < 8) return false;
    static std::atomic<bool> attr[64];
    if (!attr[dev].load(std::memory_order_acquire)) {
        const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
        if (cudaFuncSetAttribute(block_scores_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}
}  // namespace

bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * TC_QT) return false;
    if (!tc_device_ok()) return false;
    const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t per = (int64_t) TC_NB * TC_ITER;
    const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + TC_QT - 1) / TC_QT));
    block_scores_tc_kernel<<<grid, 128, bytes, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach,
                                                                         scores);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { qwada::log::error("qwada", "qsa_block_scores_tc: %s", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        qwada::log::error("qwada", "qsa_block_topk: unsupported geometry or cap");
        std::exit(1);
    }
    block_topk_kernel<<<(unsigned) nq, TOPK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids, nullptr);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { qwada::log::error("qwada", "qsa_block_topk: %s", cudaGetErrorString(e)); std::exit(1); }
}

namespace {
bool topk_cluster_launch(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return true;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s) || nq > 65535 || max_blocks <= 0) return false;
    const int64_t per_cta = (max_blocks + CL_N - 1) / CL_N;
    if (per_cta * R + R >= 65536) return false;   // the kernel's 16-bit counts: the one-CTA kernels take it
    const size_t smem = (size_t) per_cta * sizeof(uint32_t);
    const auto kern = block_topk_cluster_kernel;
    // Per device (a layer split runs on several): 1 the cluster kernel runs here, 2 it does not. It needs thread-block clusters (the
    // card's) AND code built for it: a build with only older code JIT-compiles their PTX, whose
    // copy of this kernel is a trap - the function's PTX version says which. `opt`: the dynamic shared memory opted in.
    static int ok[64] = {};
    static size_t opt[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int major = 0;
        cudaFuncAttributes fa{};
        const bool code = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          major >= 9 &&
                          cudaFuncGetAttributes(&fa, kern) == cudaSuccess && fa.ptxVersion >= 90 &&
                          fa.binaryVersion >= 90;
        cudaGetLastError();
        ok[dev] = code ? 1 : 2;
    }
    if (ok[dev] != 1) return false;
    if (smem > opt[dev]) {   // a larger capacity: opt in, and check that a cluster of CL_N such CTAs can be resident
        int clusters = 0;
        cudaLaunchConfig_t q{};
        cudaLaunchAttribute qa[1];
        qa[0].id = cudaLaunchAttributeClusterDimension;
        qa[0].val.clusterDim.x = CL_N;
        qa[0].val.clusterDim.y = 1;
        qa[0].val.clusterDim.z = 1;
        q.gridDim = dim3(CL_N, 1, 1);
        q.blockDim = dim3(CL_T, 1, 1);
        q.dynamicSmemBytes = smem;
        q.attrs = qa;
        q.numAttrs = 1;
        if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) !=
                cudaSuccess ||
            cudaOccupancyMaxActiveClusters(&clusters, kern, &q) != cudaSuccess || clusters < 1) {
            cudaGetLastError();
            return false;    // this capacity takes the one-CTA kernels; a smaller one may still fit
        }
        opt[dev] = smem;
    }
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = CL_N;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(CL_N, (unsigned) nq, 1);
    cfg.blockDim = dim3(CL_T, 1, 1);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = (cudaStream_t) stream;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (pdl_launch_wanted()) {   // a dependent of the scores kernel
        at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs = 2;
    }
    const cudaError_t e = cudaLaunchKernelEx(&cfg, kern, scores, steps, max_blocks, cap, ids);
    if (e != cudaSuccess) { qwada::log::error("qwada", "qsa_block_topk cluster: %s", cudaGetErrorString(e)); std::exit(1); }
    return true;
}
}  // namespace

bool qsa_block_topk_cluster(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes& s, int32_t* ids, void* stream) {
    return topk_cluster_launch(scores, steps, nq, max_blocks, cap, s, ids, stream);
}

size_t qsa_topk_coop_scratch_bytes() { return sizeof(CoopQuery) * CO_MAXQ; }

namespace {
// One CTA per query: keys in registers when every query's blocks fit (contexts up to ~135K cells), else the same
// threads reading them from memory; the same ids.  listed: as block_topk_kernel's.
void topk_rows(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
               const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks, const int* listed) {
    const int64_t reach = max_blocks;
    const int64_t fit = (int64_t) TK_T * TK_PER;
    // a prompt batch whose queries hold fewer blocks than these is faster on the reference kernel than on the register
    // kernel (rows that fit it) or the wide one
    constexpr int64_t kRegMinBlocks = 4096, kWideMinBlocks = 4608;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        qwada::log::error("qwada", "qsa_block_topk: unsupported geometry or cap");
        std::exit(1);
    }
    const cudaStream_t st = (cudaStream_t) stream;
    if (active_blocks > 0 && active_blocks < (reach > fit ? kWideMinBlocks : kRegMinBlocks))
        block_topk_kernel<<<(unsigned) nq, TOPK_T, 0, st>>>(scores, steps, max_blocks, cap, ids, listed);
    else if (reach > fit)   // past the register kernel's reach
        block_topk_wide_kernel<<<(unsigned) nq, TK_T, 0, st>>>(scores, steps, max_blocks, cap, ids, listed);
    else if (reach <= (int64_t) TK_T * 8)   // the smallest build that holds the keys: TK_PER keys exceed the registers
        block_topk_reg_kernel<8><<<(unsigned) nq, TK_T, 0, st>>>(scores, steps, max_blocks, cap, ids, listed);
    else if (reach <= (int64_t) TK_T * 16)
        block_topk_reg_kernel<16><<<(unsigned) nq, TK_T, 0, st>>>(scores, steps, max_blocks, cap, ids, listed);
    else
        block_topk_reg_kernel<TK_PER><<<(unsigned) nq, TK_T, 0, st>>>(scores, steps, max_blocks, cap, ids, listed);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { qwada::log::error("qwada", "qsa_block_topk: %s", cudaGetErrorString(e)); std::exit(1); }
}
}  // namespace

void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks, void* coop_scratch) {
    if (nq <= 0) return;
    // a cluster of CL_N CTAs per query for the calls of a few queries (decode windows); the same ids
    if (nq <= CL_MAXQ && qsa_block_topk_cluster(scores, steps, nq, max_blocks, cap, s, ids, stream)) return;
    // without clusters, a cooperative grid of CTAs per query; the same ids
    if (topk_coop_launch(scores, steps, nq, max_blocks, cap, s, ids, coop_scratch, stream)) return;
    topk_rows(scores, steps, nq, max_blocks, cap, s, ids, stream, active_blocks, nullptr);
}


// ==== Two-pass block scores (the bound and the cut-off rule: qsa_two_pass.hpp) ====
// qsa_block_scores_tc scores every block in 3xTF32.  Here every block is scored once in single-pass FP16 (S1), a
// per-block bound eps encloses the 3xTF32 score S3 in [S1 - eps, S1 + eps], and only the blocks whose interval
// reaches the query's top-k cut-off are scored again, with block_scores_tc_kernel's arithmetic, bit for bit.
// qsa_block_topk then reads a row whose every block lies on the same side of the threshold as in the 3xTF32 row and
// whose blocks at the threshold hold their 3xTF32 scores: the same threshold, the same ties, the same cells.  The
// row itself differs (kept blocks hold S1), so it is for qsa_block_topk only.
namespace {
namespace tp = qwada::kernels::two_pass;

__device__ unsigned long long g_tp_stats[tp::kStatCount];

constexpr int TP1_ITER = 16;     // 32-block tiles per single-pass CTA (its query rows are loaded once)
constexpr int TP1_QT = 2;        // 16-query tiles per single-pass CTA (they share the CTA's keys)
constexpr int TP1_T = TP1_QT * 128;   // the single-pass CTA's threads: a warp per query tile and 8 blocks
constexpr int TP1_QS = IDX_HEADS * IDX_DIM + 8;   // single-pass row strides in halves (conflict-free ldmatrix rows)
constexpr int TP1_KS = IDX_DIM + 8;
constexpr int TP1_SMEM = (TP1_QT * TC_QT * TP1_QS + TC_NB * TP1_KS) * 2;
constexpr int TPB_T = 512;       // the band kernel's threads (one query per CTA)
static_assert(TPB_T == IDX_HEADS * IDX_DIM, "the band kernel reads one query element per thread");

__device__ __forceinline__ float tp_inf() { return __int_as_float(0x7f800000); }
__device__ __forceinline__ float tp_key_float(uint32_t k) {   // order_key's inverse (keys of non-NaN floats)
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

// The single-pass operand (qsa_two_pass.hpp's h): FP16, nearest even; |x| < 2^-14 gives 0, so no subnormal reaches
// an MMA.
__device__ __forceinline__ float tp_h16_in(float x) { return fabsf(x) < 0x1p-14f ? 0.0f : x; }
__device__ __forceinline__ uint32_t tp_h2(float lo, float hi) {   // two operands, `lo` in the low half
    const __half2 v = __floats2half2_rn(tp_h16_in(lo), tp_h16_in(hi));
    return *reinterpret_cast<const uint32_t*>(&v);
}
// Per element the larger magnitude of the two splits' high parts (h(x), tf32(x)) and of their low parts
// (x - h(x), tf32(x - tf32(x))): the norms over these bound both splits' norms.
__device__ __forceinline__ void tp_split_max(float x, float& hi, float& lo) {
    const float h = __half2float(__float2half_rn(tp_h16_in(x))), th = __uint_as_float(tf32_hi(x));
    hi = fmaxf(fabsf(h), fabsf(th));
    lo = fmaxf(fabsf(x - h), fabsf(__uint_as_float(tf32_hi(x - th))));
}

// The single-pass enclosure of block b's 3xTF32 score from its single-pass score s: [lo, hi], eps rounded up and the
// ends rounded outwards.  False: no bound (a non-finite score, norm or coefficient, or a bound past kMaxEps).
__device__ __forceinline__ bool tp_interval(float s, float2 kn, float P, float Q, float& lo, float& hi, float& e) {
    e = __fmaf_ru(P, kn.y, __fmaf_ru(Q, kn.x, tp::kAbs));
    if (!(e <= tp::kMaxEps) || !(fabsf(s) <= FLT_MAX)) return false;
    lo = __fsub_rd(s, e);
    hi = __fadd_ru(s, e);
    return true;
}

// The key norms (upper bounds): per pooled block the high and low norms over both splits (tp_split_max), every
// square, sum and root rounded up; a non-finite norm becomes +inf (its blocks are never bounded).  One warp per
// block, eight blocks per CTA `cta`.
__device__ __forceinline__ void tp_keys_stage(int64_t cta, const float* __restrict__ pooled, int64_t n_blocks,
                                              float2* __restrict__ kn) {
    const int64_t b = cta * 8 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 v = reinterpret_cast<const float4*>(pooled + b * IDX_DIM)[lane];
    const float x[4] = {v.x, v.y, v.z, v.w};
    float sh = 0.0f, sl = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float h, l;
        tp_split_max(x[j], h, l);
        sh = __fmaf_ru(h, h, sh);
        sl = __fmaf_ru(l, l, sl);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sh = __fadd_ru(sh, __shfl_xor_sync(0xffffffffu, sh, o));
        sl = __fadd_ru(sl, __shfl_xor_sync(0xffffffffu, sl, o));
    }
    if (lane == 0) {
        float kh = __fsqrt_ru(sh), kl = __fsqrt_ru(sl);
        if (!(kh <= FLT_MAX)) kh = tp_inf();
        if (!(kl <= FLT_MAX)) kl = tp_inf();
        kn[b] = make_float2(kh, kl);
    }
}
__global__ void __launch_bounds__(256) tp_keys_kernel(const float* __restrict__ pooled, int64_t n_blocks,
                                                      float2* __restrict__ kn) {
    tp_keys_stage(blockIdx.x, pooled, n_blocks, kn);
}

// Pass 1: S1 = sum over the heads of relu(h(q) . h(k)), FP16 operands and FP32 accumulation, 8 m16n8k16 MMAs per
// head.  A CTA is TP1_QT tiles of 16 queries from query group `qg` (their FP16 rows in shared memory; the CTAs that
// run together read the same keys) and `iters` tiles of 32 columns from range `br`, the next tile's keys loaded into
// registers under the current tile's MMAs; column c is block c * stride and goes to out[query * opitch + c].  Warp w
// takes query tile w / 4 and columns 8 (w % 4) .. + 7 of the tile, every head: its B fragments serve the four heads,
// and the head sum stays in registers.  Blocks < n_bid only; the tail block is block_scores_tail_kernel's.  With
// `tiles`, clears the tile flags the band kernel sets; when listing, lists each query's candidates (S1 + eps >= F,
// from `pqf`) and flags a block with no bound (`cn`: count, flag).
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
template <int kIters, bool kStrided, bool kListing, bool kCandidatesOnly>
__device__ __forceinline__ void tp_score1_stage(int64_t qg, int64_t br, int64_t stride_arg,
                                                const float* __restrict__ pooled, const float* __restrict__ q_idx,
                                                const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks,
                                                int64_t reach, float* __restrict__ out, int64_t opitch,
                                                int* __restrict__ tiles, const float2* __restrict__ kn,
                                                const float4* __restrict__ pqf, int* __restrict__ cn,
                                                int32_t* __restrict__ cand) {
    static_assert(!(kStrided && kListing), "the listing pass reads every block");
    constexpr int iters = kIters;
    const int64_t stride = kStrided ? stride_arg : 1;
    extern __shared__ __align__(16) __half tp1_sm[];
    __half* sQ = tp1_sm;                              // [TP1_QT * TC_QT][TP1_QS]
    __half* sK = tp1_sm + TP1_QT * TC_QT * TP1_QS;    // [TC_NB][TP1_KS]
    __shared__ int s_nbid[TP1_QT * TC_QT], s_cc[TP1_QT * TC_QT], s_cbase[TP1_QT * TC_QT];
    __shared__ float4 s_pqf[TP1_QT * TC_QT];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, qs = w >> 2, nn = w & 3, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = qg * TP1_QT * TC_QT;
    if (tiles != nullptr && br == 0 && t < TP1_QT && q0 + t * TC_QT < nq) tiles[q0 / TC_QT + t] = 0;
    if (t < TP1_QT * TC_QT) {
        s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
        if (kListing) s_pqf[t] = q0 + t < nq ? pqf[q0 + t] : make_float4(0.f, 0.f, tp_inf(), 0.f);
        s_cc[t] = 0;
    }
    for (int i = t; i < TP1_QT * TC_QT * IDX_HEADS * IDX_DIM / 4; i += TP1_T) {
        const int r = i / (IDX_HEADS * IDX_DIM / 4), c = i % (IDX_HEADS * IDX_DIM / 4);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + r < nq) v = reinterpret_cast<const float4*>(q_idx + (q0 + r) * (IDX_HEADS * IDX_DIM))[c];
        *reinterpret_cast<uint2*>(sQ + r * TP1_QS + c * 4) = make_uint2(tp_h2(v.x, v.y), tp_h2(v.z, v.w));
    }
    __syncthreads();
    int hi_nbid = 0;
    for (int i = 0; i < TP1_QT * TC_QT; ++i) hi_nbid = max(hi_nbid, s_nbid[i]);
    constexpr bool listing = kListing;
    const int r0 = qs * TC_QT + gid, r1 = r0 + 8;
    // rows r0 and r1: the blocks they score (b < lim) and where their scores go
    const int lim0 = q0 + r0 < nq ? (int) min((int64_t) s_nbid[r0], max_blocks) : 0;
    const int lim1 = q0 + r1 < nq ? (int) min((int64_t) s_nbid[r1], max_blocks) : 0;
    float* const o0 = out + (q0 + r0 < nq ? q0 + r0 : 0) * opitch;
    float* const o1 = out + (q0 + r1 < nq ? q0 + r1 : 0) * opitch;
    const float4 f0 = listing ? s_pqf[r0] : make_float4(0.f, 0.f, 0.f, 0.f);   // P, Q, F of rows r0 and r1
    const float4 f1 = listing ? s_pqf[r1] : make_float4(0.f, 0.f, 0.f, 0.f);
    constexpr int kLoads = TC_NB * IDX_DIM / 4 / TP1_T;   // float4 of a key tile per thread
    float4 v[kLoads];                                // the next tile's keys, loaded under this tile's MMAs
    float4 kq = make_float4(0.f, 0.f, 0.f, 0.f);    // ... and the norms of this thread's two blocks (listing)
    auto fetch = [&](int64_t c0) {
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            const int i = t + j * TP1_T, r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
            const int64_t b = (c0 + r) * stride;
            v[j] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b < hi_nbid) v[j] = reinterpret_cast<const float4*>(pooled + b * IDX_DIM)[c];
        }
        if (listing) {
            const int64_t b = c0 + nn * 8 + 2 * tig;
            if (b + 1 < max_blocks) {
                kq = *reinterpret_cast<const float4*>(kn + b);
            } else {
                const float2 k0 = b < max_blocks ? kn[b] : make_float2(0.f, 0.f);
                kq = make_float4(k0.x, k0.y, 0.f, 0.f);
            }
        }
    };
    // ldmatrix rows: A (16 x 16 of query tile qs, head h, step s), lane l gives row l % 8 + 8 ((l / 8) % 2) and
    // columns 8 (l / 16) ..; B (8 blocks x 32 of k), row l % 8 and columns 8 (l / 8) ..
    const __half* qa = sQ + (qs * TC_QT + (lane & 7) + 8 * ((lane >> 3) & 1)) * TP1_QS + 8 * (lane >> 4);
    const __half* kb = sK + (nn * 8 + (lane & 7)) * TP1_KS + 8 * (lane >> 3);
    // the candidate test of a score sc in the row (P, Q, F in f; the block's norms k): bit `bit` of mm when it is a
    // candidate, nb when it has no bound
    uint32_t m[4] = {0u, 0u, 0u, 0u};
    bool nob[2] = {false, false};
    auto test = [&](uint32_t& mm, bool& nb, uint32_t bit, float sc, const float4& f, float2 k) {
        float lo, hi, e;
        const bool bd = tp_interval(sc, k, f.x, f.y, lo, hi, e);
        nb |= !bd;
        if (bd && hi >= f.z) mm |= bit;
    };
    fetch(br * iters * TC_NB);
    for (int it = 0; it < iters; ++it) {
        const int64_t b0 = (br * iters + it) * TC_NB;
        if (b0 >= reach || b0 * stride >= hi_nbid) break;
        if (it > 0) __syncthreads();                  // the previous tile's sK reads are done
        const float4 kc = kq;
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            const int i = t + j * TP1_T, r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
            *reinterpret_cast<uint2*>(sK + r * TP1_KS + c * 4) =
                make_uint2(tp_h2(v[j].x, v[j].y), tp_h2(v[j].z, v[j].w));
        }
        __syncthreads();
        if (it + 1 < iters && b0 + TC_NB < reach) fetch(b0 + TC_NB);
        uint32_t bf[8][2];
#pragma unroll
        for (int x = 0; x < 4; ++x) {
            uint32_t r[4];
            ldsm_x4(r, kb + 32 * x);
            bf[2 * x][0] = r[0]; bf[2 * x][1] = r[1]; bf[2 * x + 1][0] = r[2]; bf[2 * x + 1][1] = r[3];
        }
        float tot[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int st = 0; st < 8; ++st) {
                uint32_t a[4];
                ldsm_x4(a, qa + h * IDX_DIM + 16 * st);
                mma_f16(acc, a, bf[st]);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) tot[e] += acc[e] > 0.0f ? acc[e] : 0.0f;
        }
        const int c = (int) b0 + nn * 8 + 2 * tig, b = c * (int) stride;
        const uint32_t bit = 1u << it;
#pragma unroll
        for (int y = 0; y < 2; ++y) {
            const int lim = y ? lim1 : lim0;
            float* const o = y ? o1 : o0;
            const float4& f = y ? f1 : f0;
            if (b < lim) {
                if (listing) test(m[2 * y], nob[y], bit, tot[2 * y], f, make_float2(kc.x, kc.y));
                if (!kCandidatesOnly || (m[2 * y] & bit)) o[c] = tot[2 * y];
            }
            if (b + (int) stride < lim) {
                if (listing) test(m[2 * y + 1], nob[y], bit, tot[2 * y + 1], f, make_float2(kc.z, kc.w));
                if (!kCandidatesOnly || (m[2 * y + 1] & bit)) o[c + 1] = tot[2 * y + 1];
            }
        }
    }
    // the candidates: places in the CTA's share of each query's list, one count update per query, then the blocks
    if constexpr (kListing) {
        static_assert(kIters <= 32, "a candidate bit per tile");
        int pos[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) pos[e] = m[e] != 0u ? atomicAdd(&s_cc[e < 2 ? r0 : r1], __popc(m[e])) : 0;
        if (nob[0]) cn[2 * (q0 + r0) + 1] = 1;           // only rows inside nq test a block
        if (nob[1]) cn[2 * (q0 + r1) + 1] = 1;
        __syncthreads();
        if (t < TP1_QT * TC_QT && s_cc[t] > 0) s_cbase[t] = atomicAdd(&cn[2 * (q0 + t)], s_cc[t]);
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = e < 2 ? r0 : r1;
            int p = s_cbase[r] + pos[e];
            for (uint32_t mm = m[e]; mm != 0u; mm &= mm - 1u, ++p) {
                const int64_t blk = ((br * iters + __ffs(mm) - 1) * TC_NB + nn * 8 + 2 * tig + (e & 1)) * stride;
                if (p < tp::kCandCap) cand[(q0 + r) * tp::kCandCap + p] = (int32_t) blk;
            }
        }
    }
}
template <int kIters, bool kStrided, bool kListing, bool kCandidatesOnly = false>
__global__ void __launch_bounds__(TP1_T) tp_score1_kernel(int64_t stride, const float* __restrict__ pooled,
                                                          const float* __restrict__ q_idx,
                                                          const int32_t* __restrict__ steps, int64_t nq,
                                                          int64_t max_blocks, int64_t reach, float* __restrict__ out,
                                                          int64_t opitch, int* __restrict__ tiles,
                                                          const float2* __restrict__ kn, const float4* __restrict__ pqf,
                                                          int* __restrict__ cn, int32_t* __restrict__ cand) {
    tp_score1_stage<kIters, kStrided, kListing, kCandidatesOnly>(
        blockIdx.x, blockIdx.y, stride, pooled, q_idx, steps, nq, max_blocks, reach, out, opitch, tiles, kn, pqf, cn, cand);
}

// block_topk_kernel's threshold over a list in shared memory: the largest key k such that the weighted entries with
// a key >= k reach `width`, 8 bits a pass with that kernel's digit rule (the largest digit whose cells at or above it
// reach the width, else 0).  unit: every entry weighs 1 (the sample); else a listed block weighs R and the tail block
// n_bid w_tail.  Every thread of the CTA calls it; it ends synchronized.
__device__ uint32_t tp_select(const uint32_t* __restrict__ key, const int32_t* __restrict__ blk, int n, int width,
                              bool unit, int64_t n_bid, int w_tail, int* hist, int* s_misc) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TPB_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i0 = 0; i0 < n; i0 += TPB_T) {       // the same trip count in every thread: whole warps match
            const int i = i0 + t;
            const uint32_t k = i < n ? key[i] : 0u;
            const bool hit = i < n && (k & hi_mask) == (prefix & hi_mask);
            const bool tail = hit && !unit && blk[i] == n_bid;
            const int d = (int) ((k >> shift) & 255u);
            const int g = hit && !tail ? d : 256;
            const unsigned grp = __match_any_sync(0xffffffffu, g);   // one add per digit and warp
            if (g < 256 && lane == __ffs(grp) - 1) atomicAdd(&hist[d], (unit ? 1 : R) * __popc(grp));
            if (tail) atomicAdd(&hist[d], w_tail);
        }
        __syncthreads();
        if (warp == 0) {                              // the digit: lane l holds digits 8l .. 8l + 7
            int v[8], local = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) { v[j] = hist[lane * 8 + j]; local += v[j]; }
            int suf = local;                          // cells in this lane's digits and every higher one
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += y;
            }
            int cum = above + suf - local, best = -1, best_cum = 0;
#pragma unroll
            for (int j = 7; j >= 0; --j) {
                const int dd = lane * 8 + j;
                if (best < 0 && dd >= 1 && cum + v[j] >= width) { best = dd; best_cum = cum; }
                cum += v[j];
            }
            const unsigned m = __ballot_sync(0xffffffffu, best >= 0);
            const int top = m ? 31 - __clz((int) m) : 0;
            const int dsel = __shfl_sync(0xffffffffu, best, top), csel = __shfl_sync(0xffffffffu, best_cum, top);
            const int all = __shfl_sync(0xffffffffu, suf, 0), h0 = __shfl_sync(0xffffffffu, v[0], 0);
            if (lane == 0) {
                s_misc[0] = m ? dsel : 0;
                s_misc[1] = m ? csel : above + all - h0;   // digit 0: every cell of digits 1..255 is above it
            }
        }
        __syncthreads();
        prefix |= (uint32_t) s_misc[0] << shift;
        above = s_misc[1];
        __syncthreads();
    }
    return prefix;
}

// Steps 1 and 2 of the band kernel (below) for query `qi`: P and Q rounded up (`full`: no bound for the query) and F
// from the sample, every `stride`-th block: block i * stride scored in smp[i * sstride], the tail block in the row
// `sc`.  Every thread of the CTA calls it.
__device__ void tp_cut(int64_t qi, const float* __restrict__ sc, const float* __restrict__ smp, int64_t sstride,
                       const float* __restrict__ q_idx, const float2* __restrict__ kn, int64_t n_bid, int w_tail,
                       int64_t width, int64_t stride, uint32_t* c_key, int32_t* c_blk, int* hist, int* s_misc,
                       float& P, float& Q, float& F, bool& full) {
    __shared__ float s_P, s_Q;
    __shared__ double s_hn[TPB_T / 32][2], s_rt[2 * IDX_HEADS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    {   // 1. a, c = the high and low head norms over both splits (tp_split_max) summed, rounded up; warps 4h .. 4h + 3
        // hold head h
        float hx, lx;
        tp_split_max(q_idx[qi * IDX_HEADS * IDX_DIM + t], hx, lx);
        double sh = __dmul_ru((double) hx, (double) hx), sl = __dmul_ru((double) lx, (double) lx);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sh = __dadd_ru(sh, __shfl_xor_sync(0xffffffffu, sh, o));
            sl = __dadd_ru(sl, __shfl_xor_sync(0xffffffffu, sl, o));
        }
        if (lane == 0) { s_hn[warp][0] = sh; s_hn[warp][1] = sl; }
        __syncthreads();
        if (t < 2 * IDX_HEADS) {                      // a square root a thread: head t / 2, high or low
            double e = 0.0;
            for (int w = 0; w < 4; ++w) e = __dadd_ru(e, s_hn[4 * (t >> 1) + w][t & 1]);
            s_rt[t] = __dsqrt_ru(e);
        }
        __syncthreads();
        if (t == 0) {
            double a = 0.0, c = 0.0;
            for (int hh = 0; hh < IDX_HEADS; ++hh) {
                a = __dadd_ru(a, s_rt[2 * hh]);
                c = __dadd_ru(c, s_rt[2 * hh + 1]);
            }
            double p = 0.0, q = 0.0;
            tp::coefficients(a, c, p, q);             // RN in double: far inside kSlack
            s_P = __double2float_ru(p);
            s_Q = __double2float_ru(q);
        }
        __syncthreads();
    }
    P = s_P;
    Q = s_Q;
    full = !(P <= tp::kMaxEps && Q <= tp::kMaxEps);
    F = -tp_inf();
    const int64_t nb = n_bid + 1;
    if (!full && nb > tp::kCandCap) {                 // 2. the sample
        const int ns = (int) ((nb + stride - 1) / stride);
        for (int i = t; i < ns; i += TPB_T) {
            const int64_t b = (int64_t) i * stride;
            uint32_t k = 0u;                          // no bound, or no cells: the lowest key
            if (b < n_bid) {
                float lo, hi, e;
                if (tp_interval(smp[i * sstride], kn[b], P, Q, lo, hi, e)) k = order_key(lo);
            } else if (w_tail > 0) {
                k = order_key(sc[b]);
            }
            c_key[i] = k;
        }
        __syncthreads();
        const int ks = (int) (2 * ((width + R * stride - 1) / (R * stride)) + 16);
        const uint32_t fk = tp_select(c_key, c_blk, ns, ks < ns ? ks : ns, true, n_bid, w_tail, hist, s_misc);
        if (fk != 0u) F = tp_key_float(fk);
    }
}

// The band kernel's steps 1 and 2 ahead of pass 1, which lists the candidates: P, Q and F of query `qi` in pqf (F =
// +inf, so nothing listed, for a query that selects every cell or has no bound; w = 1: no bound), its candidate count
// and no-bound flag cleared.
__global__ void __launch_bounds__(TPB_T) tp_cut_kernel(const float* __restrict__ scores,
                                                       const float* __restrict__ q_idx,
                                                       const int32_t* __restrict__ steps, int64_t max_blocks,
                                                       int64_t stride, const float* __restrict__ samp,
                                                       const float2* __restrict__ kn, float4* __restrict__ pqf,
                                                       int* __restrict__ cn) {
    extern __shared__ __align__(16) uint32_t tp_sm[];
    __shared__ int hist[256];
    __shared__ int s_misc[2];
    const int64_t qi = blockIdx.x;
    const int t = threadIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (t == 0) { cn[2 * qi] = 0; cn[2 * qi + 1] = 0; }
    if (n_kv <= width) {
        if (t == 0) pqf[qi] = make_float4(0.f, 0.f, tp_inf(), 0.f);
        return;
    }
    float P, Q, F;
    bool full;
    tp_cut(qi, scores + qi * max_blocks, samp + qi * tp::kCandCap, 1, q_idx, kn, n_bid, (int) (n_kv - n_bid * R),
           width, stride, tp_sm, reinterpret_cast<int32_t*>(tp_sm + tp::kCandCap), hist, s_misc, P, Q, F, full);
    if (t == 0) pqf[qi] = make_float4(P, Q, full ? tp_inf() : F, full ? 1.f : 0.f);
}

// Per query `qi`: the blocks to score again.  1. the coefficients P, Q (qsa_two_pass.hpp) from the query's head norms;
// 2. a candidate threshold F from every `stride`-th block (only when the blocks outnumber the list): the ks-th largest
// sampled S1 - eps (steps 1 and 2 come from pqf when pass 1 listed the candidates); 3. the candidates pass 1 listed
// (`cand`), else one read of every block: the candidates (S1 + eps >= F), the cells with S1 - eps >= F (at least
// `width` of them, so the 3xTF32 row's threshold T and the single-pass one T1 are both >= F and every block that
// matters below is a candidate) and E = the largest candidate eps; 4. T1 over the candidates; 5. T lies in
// [max(T1 - E, F), T1 + E]: a candidate whose interval reaches it (and is not the exact tail block) is listed for a
// re-score, by its column residue b % 8.  A query that cannot be settled (no bound for some candidate, a list or a
// residue list full, too few cells above F) is flagged: its 16-query tile is scored again in full.  With `lst` set, a
// settled query also writes its short list (qsa_two_pass.hpp: every candidate whose S1 + eps reaches the window's
// lower end, in any order) and lst_n[qi] its length; -1: no list (identity, flagged, or the list full).
__device__ __forceinline__ void tp_band_stage(int64_t qi, const float* __restrict__ scores,
                                              const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                                              int64_t max_blocks, int64_t stride, const float2* __restrict__ kn,
                                              float2* __restrict__ qc, int* __restrict__ mode, int* __restrict__ cnt,
                                              int* __restrict__ ids, int* __restrict__ tiles, int* __restrict__ lst_n,
                                              int32_t* __restrict__ lst, const float4* __restrict__ pqf,
                                              const int* __restrict__ cn, const int32_t* __restrict__ cand,
                                              bool candidates_only) {
    extern __shared__ __align__(16) uint32_t tp_sm[];
    uint32_t* c_key = tp_sm;                                           // [kCandCap] S1 keys (first: the sample)
    int32_t* c_blk = reinterpret_cast<int32_t*>(tp_sm + tp::kCandCap);  // [kCandCap] their blocks
    __shared__ int hist[256];
    __shared__ int s_misc[2], s_n, s_bad, s_wf[TPB_T / 32], s_cnt[8], s_lst;
    __shared__ float s_e[TPB_T / 32], s_E;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (qi == 0 && t == 0) atomicAdd(&g_tp_stats[tp::kStCalls], 1ull);
    if (n_kv <= width) {                              // every cell is selected: qsa_block_topk reads no score
        if (t == 0) {
            mode[qi] = 0;
            if (lst_n) lst_n[qi] = -1;
            atomicAdd(&g_tp_stats[tp::kStIdentity], 1ull);
        }
        return;
    }
    if (t == 0) { s_n = 0; s_bad = 0; s_lst = 0; }
    if (t < 8) s_cnt[t] = 0;
    const int64_t nb = n_bid + 1;
    const int w_tail = (int) (n_kv - n_bid * R);
    const float* sc = scores + qi * max_blocks;
    float P, Q, F;
    bool full;
    if (cand != nullptr) {
        const float4 f = pqf[qi];
        P = f.x;
        Q = f.y;
        F = f.z;
        full = f.w != 0.f;
    } else {
        tp_cut(qi, sc, sc, stride, q_idx, kn, n_bid, w_tail, width, stride, c_key, c_blk, hist, s_misc, P, Q, F, full);
    }
    __syncthreads();
    int wf = 0;
    float emax = 0.0f;
    bool bad = false;
    if (!full && cand != nullptr) {                   // 3. the candidates pass 1 listed
        const int nc = cn[2 * qi];
        bad = cn[2 * qi + 1] != 0;
        const int m = bad ? 0 : nc < tp::kCandCap ? nc : tp::kCandCap;
        for (int i = t; i < m; i += TPB_T) {
            const int32_t b = cand[qi * tp::kCandCap + i];
            const float s = sc[b];
            float lo, hi, e;
            tp_interval(s, kn[b], P, Q, lo, hi, e);   // bounded in pass 1: the same result
            if (lo >= F) wf += R;
            c_key[i] = order_key(s);
            c_blk[i] = b;
            emax = fmaxf(emax, e);
        }
        if (t == 0) {
            int n = nc;
            if (w_tail > 0 && sc[n_bid] >= F) {       // the tail block holds its 3xTF32 score: lo = hi
                if (n < tp::kCandCap) { c_key[n] = order_key(sc[n_bid]); c_blk[n] = (int32_t) n_bid; }
                ++n;
                wf += w_tail;
            }
            s_n = n;
        }
    } else if (!full) {                               // 3. one read of every block
        for (int64_t b = t; b < nb; b += TPB_T) {
            float lo, hi, e = 0.0f, s;
            int w;
            if (b < n_bid) {
                w = R;
                s = sc[b];
                if (!tp_interval(s, kn[b], P, Q, lo, hi, e)) { bad = true; continue; }
            } else {
                w = w_tail;
                if (w == 0) continue;
                s = lo = hi = sc[b];                  // the tail kernel's score: the 3xTF32 row's
            }
            if (lo >= F) wf += w;
            if (hi >= F) {
                const int pos = atomicAdd(&s_n, 1);
                if (pos < tp::kCandCap) { c_key[pos] = order_key(s); c_blk[pos] = (int32_t) b; }
                emax = fmaxf(emax, e);
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        wf += __shfl_xor_sync(0xffffffffu, wf, o);
        emax = fmaxf(emax, __shfl_xor_sync(0xffffffffu, emax, o));
    }
    bad = __any_sync(0xffffffffu, bad);
    if (lane == 0) { s_wf[warp] = wf; s_e[warp] = emax; if (bad) s_bad = 1; }
    __syncthreads();
    if (t == 0) {
        int W = 0;
        float E = 0.0f;
        for (int w = 0; w < TPB_T / 32; ++w) { W += s_wf[w]; E = fmaxf(E, s_e[w]); }
        s_misc[0] = W;
        s_E = E;
    }
    __syncthreads();
    const int n = s_n;
    full = full || s_bad != 0 || n > tp::kCandCap || s_misc[0] < width;
    if (!full) {
        // 4. T1, then 5. the window [lo_b, hi_b] that holds the 3xTF32 row's threshold
        const uint32_t t1k = tp_select(c_key, c_blk, n, (int) width, false, n_bid, w_tail, hist, s_misc);
        const float T1 = tp_key_float(t1k), E = s_E;
        const float lo_b = fmaxf(__fsub_rd(T1, E), F), hi_b = __fadd_ru(T1, E);
        for (int i = t; i < n; i += TPB_T) {
            const int64_t b = c_blk[i];
            float lo, hi, e;
            if (b >= n_bid) {                         // the tail block holds its 3xTF32 score already
                hi = tp_key_float(c_key[i]);
            } else {
                tp_interval(tp_key_float(c_key[i]), kn[b], P, Q, lo, hi, e);   // bounded in 3: the same result
                if (hi >= lo_b && lo <= hi_b) {
                    const int r = (int) (b & 7);
                    const int p = atomicAdd(&s_cnt[r], 1);
                    if (p < tp::kResCap) ids[(qi * 8 + r) * tp::kResCap + p] = (int32_t) b;
                }
            }
            if (lst != nullptr && hi >= lo_b) {
                const int p = atomicAdd(&s_lst, 1);
                if (p < tp::kListCap) lst[qi * tp::kListCap + p] = (int32_t) b;
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        int tot = 0, mx = 0;
        for (int r = 0; r < 8; ++r) { tot += s_cnt[r]; mx = max(mx, s_cnt[r]); }
        // The row top-k fallback needs every score when the short list overflows.
        if (mx > tp::kResCap || (candidates_only && s_lst > tp::kListCap)) full = true;
        if (lst_n != nullptr) {
            const bool on = !full && s_lst <= tp::kListCap;
            lst_n[qi] = on ? s_lst : -1;
            if (on) {
                atomicAdd(&g_tp_stats[tp::kStListed], 1ull);
                atomicMax(&g_tp_stats[tp::kStListMax], (unsigned long long) s_lst);
            }
        }
        atomicAdd(&g_tp_stats[tp::kStQueries], 1ull);
        atomicAdd(&g_tp_stats[tp::kStBlocks], (unsigned long long) n_bid);
        if (full) {
            mode[qi] = 2;
            if (atomicExch(&tiles[qi / TC_QT], 1) == 0) atomicAdd(&g_tp_stats[tp::kStFullTiles], 1ull);
            atomicAdd(&g_tp_stats[tp::kStFull], 1ull);
        } else {
            for (int r = 0; r < 8; ++r) cnt[qi * 8 + r] = s_cnt[r];
            qc[qi] = make_float2(P, Q);
            mode[qi] = 1;
            atomicAdd(&g_tp_stats[tp::kStBand], (unsigned long long) tot);
            atomicMax(&g_tp_stats[tp::kStBandMax], (unsigned long long) tot);
            atomicAdd(&g_tp_stats[tp::kStCand], (unsigned long long) n);
            atomicMax(&g_tp_stats[tp::kStCandMax], (unsigned long long) n);
        }
    }
}
__global__ void __launch_bounds__(TPB_T) tp_band_kernel(const float* __restrict__ scores,
                                                        const float* __restrict__ q_idx,
                                                        const int32_t* __restrict__ steps, int64_t max_blocks,
                                                        const float2* __restrict__ kn, float2* __restrict__ qc,
                                                        int* __restrict__ mode, int* __restrict__ cnt,
                                                        int* __restrict__ ids, int* __restrict__ tiles,
                                                        int* __restrict__ lst_n, int32_t* __restrict__ lst,
                                                        int64_t stride, const float4* __restrict__ pqf,
                                                        const int* __restrict__ cn, const int32_t* __restrict__ cand,
                                                        bool candidates_only) {
    tp_band_stage(blockIdx.x, scores, q_idx, steps, max_blocks, stride, kn, qc, mode, cnt, ids, tiles, lst_n, lst, pqf,
                  cn, cand, candidates_only);
}

// The listed blocks of query `qi` scored again exactly as block_scores_tc_kernel scores them: the query in its row of
// the m16 tile (qi % 16), each block in its column of the n8 tile (b % 8), the same TF32 splits, the same three MMAs
// per step in the same order into the same accumulator, the same relu sum.  The other rows and columns hold zeros
// where block_scores_tc_kernel holds other queries and blocks; an MMA output element depends only on its own row of
// A, column of B and accumulator, so the element is the 3xTF32 score bit for bit.  Warp w takes tiles w, w + 4, ...:
// tile j holds the j-th listed block of every residue.
__device__ __forceinline__ void tp_rescore_stage(int64_t qi, const float* __restrict__ pooled,
                                                 const float* __restrict__ q_idx, int64_t max_blocks,
                                                 const int* __restrict__ mode, const int* __restrict__ cnt,
                                                 const int* __restrict__ ids, const int* __restrict__ tiles,
                                                 float* __restrict__ out) {
    __shared__ __align__(16) float sq[IDX_HEADS * IDX_DIM];
    __shared__ int s_cnt[8];
    if (mode[qi] != 1 || tiles[qi / TC_QT] != 0) return;   // nothing listed, or the full kernel takes the tile
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    for (int i = t; i < IDX_HEADS * IDX_DIM; i += 128) sq[i] = q_idx[qi * IDX_HEADS * IDX_DIM + i];
    if (t < 8) s_cnt[t] = cnt[qi * 8 + t];
    __syncthreads();
    int ntile = 0;
    for (int r = 0; r < 8; ++r) ntile = max(ntile, s_cnt[r]);
    const int row = (int) (qi % TC_QT);
    const bool mine0 = gid == (row & 7) && row < 8, mine1 = gid == (row & 7) && row >= 8;
    const int* lst = ids + qi * 8 * tp::kResCap;
    for (int j = warp; j < ntile; j += 4) {
        const int bcol = j < s_cnt[gid] ? lst[gid * tp::kResCap + j] : -1;   // this lane's column: gid
        const float* kr = pooled + (int64_t) (bcol >= 0 ? bcol : 0) * IDX_DIM;
        float acc[IDX_HEADS][4];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
#pragma unroll 4
        for (int k0 = 0; k0 < IDX_DIM; k0 += 8) {
            const float kx0 = bcol >= 0 ? kr[k0 + tig] : 0.f, kx1 = bcol >= 0 ? kr[k0 + tig + 4] : 0.f;
            uint32_t bh[2], bl[2];
            bh[0] = tf32_hi(kx0);
            bh[1] = tf32_hi(kx1);
            bl[0] = tf32_hi(kx0 - __uint_as_float(bh[0]));
            bl[1] = tf32_hi(kx1 - __uint_as_float(bh[1]));
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float* qa = sq + h * IDX_DIM + k0 + tig;
                const float x0 = mine0 ? qa[0] : 0.f, x1 = mine1 ? qa[0] : 0.f;
                const float x2 = mine0 ? qa[4] : 0.f, x3 = mine1 ? qa[4] : 0.f;
                uint32_t ah[4], al[4];
                ah[0] = tf32_hi(x0); ah[1] = tf32_hi(x1); ah[2] = tf32_hi(x2); ah[3] = tf32_hi(x3);
                al[0] = tf32_hi(x0 - __uint_as_float(ah[0]));
                al[1] = tf32_hi(x1 - __uint_as_float(ah[1]));
                al[2] = tf32_hi(x2 - __uint_as_float(ah[2]));
                al[3] = tf32_hi(x3 - __uint_as_float(ah[3]));
                mma_tf32(acc[h], al, bh);
                mma_tf32(acc[h], ah, bl);
                mma_tf32(acc[h], ah, bh);
            }
        }
        if (gid == (row & 7)) {                       // row `row`, columns 2 tig and 2 tig + 1
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int c = 2 * tig + jj;
                if (j >= s_cnt[c]) continue;
                const int64_t b = lst[c * tp::kResCap + j];
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = row >= 8 ? (jj ? acc[h][3] : acc[h][2]) : (jj ? acc[h][1] : acc[h][0]);
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
}
__global__ void __launch_bounds__(128) tp_rescore_kernel(const float* __restrict__ pooled,
                                                         const float* __restrict__ q_idx, int64_t max_blocks,
                                                         const int* __restrict__ mode, const int* __restrict__ cnt,
                                                         const int* __restrict__ ids, const int* __restrict__ tiles,
                                                         float* __restrict__ out) {
    tp_rescore_stage(blockIdx.x, pooled, q_idx, max_blocks, mode, cnt, ids, tiles, out);
}

// A flagged 16-query tile `qt` scored again in full: block_scores_tc_kernel's body, the CTA taking the tile only when
// the band kernel flagged it and striding over its 128-block ranges from `x0` by `xs`.  Each 32-block tile is computed
// as block_scores_tc_kernel computes it (the same shared-memory tiles, warps, MMAs and sums), so every score of the
// tile is its 3xTF32 score.
__device__ __forceinline__ void tp_full_stage(int64_t x0, int64_t xs, int64_t qt, const float* __restrict__ pooled,
                                              const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                                              int64_t nq, int64_t max_blocks, int64_t reach,
                                              const int* __restrict__ tiles, float* __restrict__ out) {
    if (tiles[qt] == 0) return;
    extern __shared__ __align__(16) float sm[];
    float* sQ = sm;                                   // [TC_QT][TC_QS]
    float* sK = sm + TC_QT * TC_QS;                   // [TC_NB][TC_KS]
    __shared__ int s_nbid[TC_QT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = qt * TC_QT;
    for (int i = t; i < TC_QT * IDX_HEADS * IDX_DIM / 4; i += 128) {
        const int r = i / (IDX_HEADS * IDX_DIM / 4), c = i % (IDX_HEADS * IDX_DIM / 4);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + r < nq) v = reinterpret_cast<const float4*>(q_idx + (q0 + r) * IDX_HEADS * IDX_DIM)[c];
        *reinterpret_cast<float4*>(sQ + r * TC_QS + c * 4) = v;
    }
    if (t < TC_QT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    int hi_nbid = 0;
    __syncthreads();
    for (int i = 0; i < TC_QT; ++i) {
        if (q0 + i >= nq) break;
        hi_nbid = max(hi_nbid, s_nbid[i]);
    }
    for (int64_t x = x0; x * TC_NB * TC_ITER < reach; x += xs) {
        for (int it = 0; it < TC_ITER; ++it) {
            const int64_t b0 = (x * TC_ITER + it) * TC_NB;
            if (b0 >= reach || b0 >= hi_nbid) break;
            __syncthreads();
            for (int i = t; i < TC_NB * IDX_DIM / 4; i += 128) {
                const int r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (b0 + r < hi_nbid) v = reinterpret_cast<const float4*>(pooled + (b0 + r) * IDX_DIM)[c];
                *reinterpret_cast<float4*>(sK + r * TC_KS + c * 4) = v;
            }
            __syncthreads();
            float acc[IDX_HEADS][4];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
            const float* kr = sK + (warp * 8 + gid) * TC_KS;
#pragma unroll 4
            for (int k0 = 0; k0 < IDX_DIM; k0 += 8) {
                const float kx0 = kr[k0 + tig], kx1 = kr[k0 + tig + 4];
                uint32_t bh[2], bl[2];
                bh[0] = tf32_hi(kx0);
                bh[1] = tf32_hi(kx1);
                bl[0] = tf32_hi(kx0 - __uint_as_float(bh[0]));
                bl[1] = tf32_hi(kx1 - __uint_as_float(bh[1]));
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float* qa = sQ + h * IDX_DIM + k0 + tig;
                    const float x0f = qa[gid * TC_QS], x1f = qa[(gid + 8) * TC_QS];
                    const float x2f = qa[gid * TC_QS + 4], x3f = qa[(gid + 8) * TC_QS + 4];
                    uint32_t ah[4], al[4];
                    ah[0] = tf32_hi(x0f); ah[1] = tf32_hi(x1f); ah[2] = tf32_hi(x2f); ah[3] = tf32_hi(x3f);
                    al[0] = tf32_hi(x0f - __uint_as_float(ah[0]));
                    al[1] = tf32_hi(x1f - __uint_as_float(ah[1]));
                    al[2] = tf32_hi(x2f - __uint_as_float(ah[2]));
                    al[3] = tf32_hi(x3f - __uint_as_float(ah[3]));
                    mma_tf32(acc[h], al, bh);
                    mma_tf32(acc[h], ah, bl);
                    mma_tf32(acc[h], ah, bh);
                }
            }
            const int64_t bc = b0 + warp * 8 + 2 * tig;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int qr = gid + half * 8;
                const int64_t qi = q0 + qr;
                if (qi >= nq) continue;
                const int nbq = s_nbid[qr];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int64_t b = bc + j;
                    if (b >= nbq || b >= max_blocks) continue;
                    float score = 0.0f;
#pragma unroll
                    for (int h = 0; h < IDX_HEADS; ++h) {
                        const float d = acc[h][half * 2 + j];
                        score += d > 0.0f ? d : 0.0f;
                    }
                    out[qi * max_blocks + b] = score;
                }
            }
        }
    }
}
__global__ void __launch_bounds__(128) tp_full_kernel(const float* __restrict__ pooled,
                                                      const float* __restrict__ q_idx,
                                                      const int32_t* __restrict__ steps, int64_t nq,
                                                      int64_t max_blocks, int64_t reach,
                                                      const int* __restrict__ tiles, float* __restrict__ out) {
    tp_full_stage(blockIdx.x, gridDim.x, blockIdx.y, pooled, q_idx, steps, nq, max_blocks, reach, tiles, out);
}

// The check of query `qi` against the 3xTF32 row and ids.  Ids: every entry qsa_block_topk wrote.  Scored-again
// blocks (listed, the tail, or every block of a full query): bitwise the 3xTF32 score.  Kept blocks: |S1 - S3| <= eps.
__device__ __forceinline__ void tp_check_stage(int64_t qi, const float* __restrict__ scores,
                                               const int32_t* __restrict__ ids, const float* __restrict__ ref,
                                               const int32_t* __restrict__ ref_ids, const int32_t* __restrict__ steps,
                                               int64_t max_blocks, int64_t cap, const float2* __restrict__ kn,
                                               const float2* __restrict__ qc, const int* __restrict__ mode,
                                               const int* __restrict__ cnt, const int* __restrict__ lists,
                                               const int* __restrict__ tiles, const int* __restrict__ cn,
                                               const int32_t* __restrict__ cand) {
    extern __shared__ uint32_t tp_mark[];
    __shared__ unsigned long long s_acc[6];
    __shared__ unsigned int s_ratio;
    const int t = threadIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (t < 6) s_acc[t] = 0ull;
    if (t == 0) s_ratio = 0u;
    const int64_t m = n_kv < width ? n_kv : width;
    unsigned long long dif = 0;
    for (int64_t j = t; j < m; j += 256) dif += ids[qi * cap + j] != ref_ids[qi * cap + j];
    const bool sparse = n_kv > width;
    const int md = !sparse ? 0 : tiles[qi / TC_QT] != 0 ? 2 : mode[qi];   // a flagged tile: every block scored again
    const int64_t nb = n_bid + 1, words = (nb + 31) / 32;
    if (sparse) for (int64_t i = t; i < words; i += 256) tp_mark[i] = 0u;
    __syncthreads();
    atomicAdd(&s_acc[0], dif);
    if (sparse && md == 1) {
        for (int r = 0; r < 8; ++r) {
            const int c = cnt[qi * 8 + r];
            for (int j = t; j < c; j += 256) {
                const int b = lists[(qi * 8 + r) * tp::kResCap + j];
                atomicOr(&tp_mark[b >> 5], 1u << (b & 31));
            }
        }
    }
    __syncthreads();
    if (sparse) {
        const float* s1 = scores + qi * max_blocks;
        const float* s3 = ref + qi * max_blocks;
        const float2 pq = md == 1 ? qc[qi] : make_float2(0.f, 0.f);
        unsigned long long again = 0, again_dif = 0, kept = 0, kept_out = 0;
        float ratio = 0.0f;
        // A settled candidate-only row contains the listed blocks and the separately scored tail.
        const bool listed = md == 1 && cand != nullptr;
        const int64_t count = listed ? cn[2 * qi] + 1 : nb;
        for (int64_t j = t; j < count; j += 256) {
            const int64_t b = !listed ? j : j + 1 == count ? n_bid : cand[qi * tp::kCandCap + j];
            const bool exact = md == 2 || b == n_bid || ((tp_mark[b >> 5] >> (b & 31)) & 1u);
            if (exact) {
                ++again;
                again_dif += __float_as_uint(s1[b]) != __float_as_uint(s3[b]);
            } else {
                ++kept;
                const float e = __fmaf_ru(pq.x, kn[b].y, __fmaf_ru(pq.y, kn[b].x, tp::kAbs));
                const double d = fabs((double) s1[b] - (double) s3[b]);
                kept_out += !(d <= (double) e);
                const float r = (float) (d / (double) e);
                ratio = fmaxf(ratio, r == r ? r : tp_inf());
            }
        }
        atomicAdd(&s_acc[1], again);
        atomicAdd(&s_acc[2], again_dif);
        atomicAdd(&s_acc[3], kept);
        atomicAdd(&s_acc[4], kept_out);
        atomicMax(&s_ratio, __float_as_uint(ratio));
    }
    __syncthreads();
    if (t == 0) {
        atomicAdd(&g_tp_stats[tp::kChkQueries], 1ull);
        if (s_acc[0]) atomicAdd(&g_tp_stats[tp::kChkIdQueries], 1ull);
        atomicAdd(&g_tp_stats[tp::kChkIdEntries], s_acc[0]);
        atomicAdd(&g_tp_stats[tp::kChkRescored], s_acc[1]);
        atomicAdd(&g_tp_stats[tp::kChkRescoredDiff], s_acc[2]);
        atomicAdd(&g_tp_stats[tp::kChkKept], s_acc[3]);
        atomicAdd(&g_tp_stats[tp::kChkKeptOut], s_acc[4]);
        atomicMax(&g_tp_stats[tp::kChkRatioMax], (unsigned long long) s_ratio);
    }
}
__global__ void __launch_bounds__(256) tp_check_kernel(const float* __restrict__ scores, const int32_t* __restrict__ ids,
                                                       const float* __restrict__ ref, const int32_t* __restrict__ ref_ids,
                                                       const int32_t* __restrict__ steps, int64_t max_blocks,
                                                       int64_t cap, const float2* __restrict__ kn,
                                                       const float2* __restrict__ qc, const int* __restrict__ mode,
                                                       const int* __restrict__ cnt, const int* __restrict__ lists,
                                                       const int* __restrict__ tiles, const int* __restrict__ cn,
                                                       const int32_t* __restrict__ cand) {
    tp_check_stage(blockIdx.x, scores, ids, ref, ref_ids, steps, max_blocks, cap, kn, qc, mode, cnt, lists, tiles,
                   cn, cand);
}

// The tensor-core scorer runs on this card (the reference of the two-pass scores), and the full kernel takes its
// shared memory.
bool tp_device_ok() {
    if (!tc_device_ok()) return false;
    static std::atomic<bool> attr[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (!attr[dev].load(std::memory_order_acquire)) {
        const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
        if (cudaFuncSetAttribute(tp_full_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}

// The top-k of a settled query from its short list (qsa_two_pass.hpp): the listed blocks ascending (a bitonic sort in
// shared memory), their row scores, tp_select's threshold (block_topk_kernel's rule over the same weights), then the
// cells as block_topk_reg_kernel emits them: every cell of a block above the threshold and the tied cells lowest
// first up to the width, ascending.  A query without a list (lst_n < 0) is the row kernels'.
__global__ void __launch_bounds__(TPB_T) tp_topk_list_kernel(const float* __restrict__ scores,
                                                             const int32_t* __restrict__ steps, int64_t max_blocks,
                                                             int64_t cap, const int* __restrict__ lst_n,
                                                             const int32_t* __restrict__ lst, int32_t* __restrict__ ids) {
    __shared__ uint32_t s_key[tp::kListCap];
    __shared__ int32_t s_blk[tp::kListCap];
    __shared__ int hist[256];
    __shared__ int s_misc[2], s_warp[33];
    const int64_t qi = blockIdx.x;
    const int n = lst_n[qi];
    if (n < 0) return;
    const int t = threadIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    const int w_tail = (int) (n_kv - n_bid * R);
    int np = 1;
    while (np < n) np <<= 1;
    const int32_t* src = lst + qi * tp::kListCap;
    for (int i = t; i < np; i += TPB_T) s_blk[i] = i < n ? src[i] : 0x7fffffff;
    __syncthreads();
    for (int k = 2; k <= np; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = t; i < np; i += TPB_T) {
                const int l = i ^ j;
                if (l > i) {
                    const int32_t a = s_blk[i], b = s_blk[l];
                    if ((a > b) == ((i & k) == 0)) { s_blk[i] = b; s_blk[l] = a; }
                }
            }
            __syncthreads();
        }
    const float* sc = scores + qi * max_blocks;
    for (int i = t; i < n; i += TPB_T) s_key[i] = order_key(sc[s_blk[i]]);
    __syncthreads();
    const uint32_t thr = tp_select(s_key, s_blk, n, (int) width, false, n_bid, w_tail, hist, s_misc);
    const int64_t eq_budget = width - s_misc[1];      // s_misc[1]: the cells above thr
    const int per = (n + TPB_T - 1) / TPB_T;
    const int i0 = min(t * per, n), i1 = min(i0 + per, n);
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : w_tail; };
    int gt = 0, eq = 0;
    for (int i = i0; i < i1; ++i) {
        const int w = weight(s_blk[i]);
        if (s_key[i] > thr) gt += w;
        else if (s_key[i] == thr) eq += w;
    }
    int tot;
    const int eq_before = block_excl_scan<TPB_T / 32>(eq, s_warp, tot);
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    int64_t wpos = block_excl_scan<TPB_T / 32>(gt + (int) my_eq, s_warp, tot);
    int64_t eq_left = my_eq;
    int32_t* out = ids + qi * cap;
    for (int i = i0; i < i1; ++i) {
        const int64_t b = s_blk[i];
        const int w = weight(b);
        if (s_key[i] > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (s_key[i] == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}
}  // namespace

uint64_t qsa_two_pass_scratch_bytes(int64_t nq_cap, int64_t max_blocks) { return two_pass::layout(nq_cap, max_blocks).total; }

bool qsa_two_pass_keys(const float* pooled, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks, void* scratch,
                       uint64_t scratch_bytes, void* stream) {
    if (!tp_device_ok() || n_blocks > max_blocks || nq_cap <= 0 || nq_cap > 4096) return false;
    const two_pass::Layout L = two_pass::layout(nq_cap, max_blocks, scratch_bytes);
    if (scratch == nullptr || scratch_bytes < L.total || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0) return false;
    if (n_blocks <= 0) return true;
    float2* kn = reinterpret_cast<float2*>(static_cast<uint8_t*>(scratch) + L.kn);
    tp_keys_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(pooled, n_blocks, kn);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { qwada::log::error("qwada", "qsa_two_pass_keys: %s", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

bool qsa_block_scores_two_pass(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                               int64_t nq, int64_t nq_cap, int64_t max_blocks, const QsaShapes& s, float* scores,
                               void* scratch, uint64_t scratch_bytes, void* stream, int64_t active_blocks,
                               int64_t list_blocks, bool candidates_only) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > nq_cap || nq_cap > 4096 ||
        !tp_device_ok())
        return false;
    const two_pass::Layout L = two_pass::layout(nq_cap, max_blocks, scratch_bytes);
    if (scratch == nullptr || scratch_bytes < L.total || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0) return false;
    uint8_t* base = static_cast<uint8_t*>(scratch);
    const float2* kn = reinterpret_cast<const float2*>(base + L.kn);
    float2* qc = reinterpret_cast<float2*>(base + L.qc);
    int* mode = reinterpret_cast<int*>(base + L.mode);
    int* cnt = reinterpret_cast<int*>(base + L.cnt);
    int* ids = reinterpret_cast<int*>(base + L.ids);
    int* tiles = reinterpret_cast<int*>(base + L.tiles);
    int* lst_n = L.listed ? reinterpret_cast<int*>(base + L.lst_n) : nullptr;
    int32_t* lst = L.listed ? reinterpret_cast<int32_t*>(base + L.lst) : nullptr;
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const bool fused = L.fused && reach >= list_blocks;
    float4* pqf = fused ? reinterpret_cast<float4*>(base + L.pqf) : nullptr;
    int* cn = fused ? reinterpret_cast<int*>(base + L.cn) : nullptr;
    int32_t* cand = fused ? reinterpret_cast<int32_t*>(base + L.cand) : nullptr;
    float* samp = fused ? reinterpret_cast<float*>(base + L.samp) : nullptr;
    const int64_t stride = tp::sample_stride(reach);
    const unsigned qtiles = (unsigned) ((nq + TC_QT - 1) / TC_QT), qgroups = (qtiles + TP1_QT - 1) / TP1_QT;
    if (fused) {     // the tail, the sample (two tiles a CTA: a short grid), then P, Q and F
        block_scores_tail_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);
        const int64_t cols = (reach + stride - 1) / stride, spc = (int64_t) TC_NB * 2;
        tp_score1_kernel<2, true, false><<<dim3(qgroups, (unsigned) ((cols + spc - 1) / spc)), TP1_T, TP1_SMEM, st>>>(
            stride, pooled, q_idx, steps, nq, max_blocks, cols, samp, tp::kCandCap, nullptr, kn, nullptr, nullptr,
            nullptr);
        tp_cut_kernel<<<(unsigned) nq, TPB_T, (size_t) tp::kCandCap * 8, st>>>(scores, q_idx, steps, max_blocks, stride,
                                                                              samp, kn, pqf, cn);
    }
    const int64_t per = (int64_t) TC_NB * TP1_ITER;
    const dim3 grid1(qgroups, (unsigned) ((reach + per - 1) / per));
    if (fused && candidates_only) {
        tp_score1_kernel<TP1_ITER, false, true, true><<<grid1, TP1_T, TP1_SMEM, st>>>(
            1, pooled, q_idx, steps, nq, max_blocks, reach, scores, max_blocks, tiles, kn, pqf, cn, cand);
    } else if (fused) {
        tp_score1_kernel<TP1_ITER, false, true><<<grid1, TP1_T, TP1_SMEM, st>>>(
            1, pooled, q_idx, steps, nq, max_blocks, reach, scores, max_blocks, tiles, kn, pqf, cn, cand);
    } else {     // the tail after pass 1, which does not write it
        tp_score1_kernel<TP1_ITER, false, false><<<grid1, TP1_T, TP1_SMEM, st>>>(
            1, pooled, q_idx, steps, nq, max_blocks, reach, scores, max_blocks, tiles, kn, nullptr, nullptr, nullptr);
        block_scores_tail_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);
    }
    tp_band_kernel<<<(unsigned) nq, TPB_T, (size_t) tp::kCandCap * 8, st>>>(scores, q_idx, steps, max_blocks, kn, qc,
                                                                           mode, cnt, ids, tiles, lst_n, lst, stride,
                                                                           pqf, cn, cand, fused && candidates_only);
    tp_rescore_kernel<<<(unsigned) nq, 128, 0, st>>>(pooled, q_idx, max_blocks, mode, cnt, ids, tiles, scores);
    const int64_t ranges = (reach + (int64_t) TC_NB * TC_ITER - 1) / ((int64_t) TC_NB * TC_ITER);
    const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
    tp_full_kernel<<<dim3((unsigned) (ranges < 32 ? ranges : 32), qtiles), 128, bytes, st>>>(pooled, q_idx, steps, nq,
                                                                                             max_blocks, reach, tiles,
                                                                                             scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        qwada::log::error("qwada", "qsa_block_scores_two_pass: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

void qsa_two_pass_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t nq_cap, int64_t max_blocks,
                       int64_t cap, const QsaShapes& s, int32_t* ids, void* scratch, uint64_t scratch_bytes,
                       void* stream, int64_t active_blocks) {
    if (nq <= 0) return;
    const two_pass::Layout L = two_pass::layout(nq_cap, max_blocks, scratch_bytes);
    if (!L.listed || scratch == nullptr || nq > nq_cap) {
        qsa_block_topk(scores, steps, nq, max_blocks, cap, s, ids, stream, active_blocks);
        return;
    }
    const uint8_t* base = static_cast<const uint8_t*>(scratch);
    const int* lst_n = reinterpret_cast<const int*>(base + L.lst_n);
    const int32_t* lst = reinterpret_cast<const int32_t*>(base + L.lst);
    topk_rows(scores, steps, nq, max_blocks, cap, s, ids, stream, active_blocks, lst_n);
    tp_topk_list_kernel<<<(unsigned) nq, TPB_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, lst_n, lst,
                                                                           ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { qwada::log::error("qwada", "qsa_two_pass_topk: %s", cudaGetErrorString(e)); std::exit(1); }
}

bool qsa_two_pass_check(const float* scores, const int32_t* ids, const float* ref_scores, const int32_t* ref_ids,
                        const int32_t* steps, int64_t nq, int64_t nq_cap, int64_t max_blocks, int64_t cap,
                        void* scratch, void* stream, uint64_t candidate_bytes) {
    if (nq <= 0 || scratch == nullptr) return true;
    const size_t mark = (size_t) ((max_blocks + 31) / 32) * 4;
    if (mark > 48 * 1024) return false;
    const two_pass::Layout L = two_pass::layout(nq_cap, max_blocks, candidate_bytes);
    const uint8_t* base = static_cast<const uint8_t*>(scratch);
    tp_check_kernel<<<(unsigned) nq, 256, mark, (cudaStream_t) stream>>>(
        scores, ids, ref_scores, ref_ids, steps, max_blocks, cap, reinterpret_cast<const float2*>(base + L.kn),
        reinterpret_cast<const float2*>(base + L.qc), reinterpret_cast<const int*>(base + L.mode),
        reinterpret_cast<const int*>(base + L.cnt), reinterpret_cast<const int*>(base + L.ids),
        reinterpret_cast<const int*>(base + L.tiles), L.fused ? reinterpret_cast<const int*>(base + L.cn) : nullptr,
        L.fused ? reinterpret_cast<const int32_t*>(base + L.cand) : nullptr);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { qwada::log::error("qwada", "qsa_two_pass_check: %s", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

bool qsa_two_pass_stats(unsigned long long* out, bool reset, void* stream) {
    const cudaStream_t st = (cudaStream_t) stream;
    void* p = nullptr;
    if (cudaGetSymbolAddress(&p, g_tp_stats) != cudaSuccess) { cudaGetLastError(); return false; }
    const size_t bytes = sizeof(unsigned long long) * two_pass::kStatCount;
    if (cudaMemcpyAsync(out, p, bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        (reset && cudaMemsetAsync(p, 0, bytes, st) != cudaSuccess) || cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

}  // namespace qwada::kernels
