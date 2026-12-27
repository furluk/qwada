// src/kernels/cuda/native_mmvq_mx.cu - native_mxfp8_mmvq (include/qwada/kernels/native_mmvq.hpp): MXFP8 rows on tensor
// cores against q8_1 activations. Adapted from Basalt.
//
// A block of 8 or 16 weight rows, its 8 logical warps taking the rows' 32-value blocks u = w + 8 j in turn; each block is
// two k16 MMAs from zero on exact operands (E4M3 codes and int8 values as f16), then added as (d_x d_w) times that to one
// of four fp32 chains (j mod 4). Each logical warp's chains are added as (c0 + c2) + (c1 + c3), the warps as
// ((w0 + w4) + (w2 + w6)) + ((w1 + w5) + (w3 + w7)). A 16-warp block pairs (c0, c2) on warps 0..7 and (c1, c3) on
// warps 8..15; a 32-warp block splits all four chains across four physical warps per logical warp. Every variant runs the
// same tree, so an output is bitwise the same across warp counts, row block sizes and column counts.
#include "qwada/kernels/native_mmvq.hpp"
#include "mx_mma.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwada::kernels {
namespace {

constexpr int kMxBlock = 132;   // block_mxfp8: 4 UE8M0 scales, then 128 E4M3 codes

// The stream's device may not be asked while it captures a graph, so the current one is.
int device_sms() {
    static std::atomic<int> known[64];
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0 && cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess)
        known[dev].store(v, std::memory_order_release);
    return v;
}

// Read-only weight load for MXFP8: wide blocks (16 or 32 warps, >= 4 superblocks per step) add a 256B L2 prefetch
// hint on the read-only path (without evict_first, so resident L2 data for adjacent kernels is not displaced); 8-warp
// blocks keep plain __ldg to avoid L2 over-fetching across high concurrent row counts.
template <int WPB>
__device__ __forceinline__ uint32_t ld_mx_u32(const void* p) {
    if constexpr (WPB >= 16) {
        uint32_t v;
        asm volatile("ld.global.nc.L2::256B.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
        return v;
    } else {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
}

/// Stage: rows [row0, row0 + RPB) of `w_base` times columns [col0, col0 + 8 CT) of `x_base` (column c at
/// `x_base + c * x_col_words`), written to `y_base + (col0 + col) * y_col_stride + row0 + row`.
/// WPB is 8 (4 chains/warp), 16 (2 chains/warp), or 32 (1 chain/warp); RPB is 8 or 16 rows/block.
template <int CT, int WPB, int RPB>
__device__ __forceinline__ void mx_mmvq_stage(const uint8_t* __restrict__ w_base, const uint32_t* __restrict__ x_base,
                                              float* __restrict__ y_base, int n_in, int ncols, int64_t x_col_words,
                                              int64_t y_col_stride, int row0, int col0, int tid, float* s_part) {
    static_assert(WPB == 8 || WPB == 16 || WPB == 32);
    static_assert(RPB == 8 || RPB == 16);
    constexpr int kThreads = 32 * WPB;
    constexpr int kChains = 32 / WPB;
    constexpr int kQ = RPB == 16 ? 4 : 2;
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wp_lo = wp & 7, wp_hi = wp >> 3;
    const int nb = n_in / 32;
    const int64_t rb = (int64_t) n_in / 128 * kMxBlock;
    const uint8_t* wra = w_base + (int64_t) (row0 + g) * rb;
    const uint8_t* wrb = wra + 8 * rb;
    // the thread's activation columns: B fragment column 8 ct + g, C fragment columns 8 ct + 2 t and the next
    const uint32_t* xg[CT];
    const uint32_t* x0[CT];
    const uint32_t* x1[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g, c0 = col0 + 8 * ct + 2 * t;
        xg[ct] = cg < ncols ? x_base + (int64_t) cg * x_col_words : nullptr;
        x0[ct] = c0 < ncols ? x_base + (int64_t) c0 * x_col_words : nullptr;
        x1[ct] = c0 + 1 < ncols ? x_base + (int64_t) (c0 + 1) * x_col_words : nullptr;
    }
    float acc[CT][kChains][kQ] = {};
    constexpr float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
    for (int m = 0; m < (nb + WPB - 1) / WPB; ++m) {
        const int u = wp + WPB * m;
        if (u >= nb) break;   // warp-uniform: the warps past the row's last block
        const int s = kChains == 1 ? 0 : (m & (kChains - 1));
        uint32_t a0[4], a1[4];
        float dwa = 1.0f, dwb = 1.0f;
        {
            const uint8_t* ba = wra + (u >> 2) * kMxBlock;
            const uint8_t* qa = ba + 4 + 32 * (u & 3) + 4 * t;
            const uint32_t wa0 = ld_mx_u32<WPB>(qa);
            const uint32_t wa1 = ld_mx_u32<WPB>(qa + 16);
            a0[0] = mxmma::e4m3x2_half2(wa0);
            a0[2] = mxmma::e4m3x2_half2(wa0 >> 16);
            a1[0] = mxmma::e4m3x2_half2(wa1);
            a1[2] = mxmma::e4m3x2_half2(wa1 >> 16);
            // Keep the 4-byte UE8M0 header on read-only L1 (__ldg): 4 warps share each superblock's header.
            dwa = mxmma::ue8m0_f32(__ldg(ba + (u & 3)));
            if constexpr (RPB == 16) {
                const uint8_t* bb = wrb + (u >> 2) * kMxBlock;
                const uint8_t* qb = bb + 4 + 32 * (u & 3) + 4 * t;
                const uint32_t wb0 = ld_mx_u32<WPB>(qb);
                const uint32_t wb1 = ld_mx_u32<WPB>(qb + 16);
                a0[1] = mxmma::e4m3x2_half2(wb0);
                a0[3] = mxmma::e4m3x2_half2(wb0 >> 16);
                a1[1] = mxmma::e4m3x2_half2(wb1);
                a1[3] = mxmma::e4m3x2_half2(wb1 >> 16);
                dwb = mxmma::ue8m0_f32(__ldg(bb + (u & 3)));
            } else {
                a0[1] = 0u; a0[3] = 0u;
                a1[1] = 0u; a1[3] = 0u;
            }
        }
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct > 0 && col0 + 8 * ct >= ncols) break;   // block-uniform: the column tiles past the call's columns
            const uint32_t q0 = xg[ct] ? __ldg(xg[ct] + 9 * u + 1 + t) : 0u;
            const uint32_t q1 = xg[ct] ? __ldg(xg[ct] + 9 * u + 5 + t) : 0u;
            const float d0 = x0[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
            const float d1 = x1[ct] ? __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
            float c[4];
            {
                uint32_t b00, b01, b10, b11;
                mxmma::s8x4_half2(q0, b00, b01);
                mxmma::s8x4_half2(q1, b10, b11);
                mxmma::mma_f16_k16(c, a0, b00, b01, kZero);
                mxmma::mma_f16_k16(c, a1, b10, b11, c);
                acc[ct][s][0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc[ct][s][0]);
                acc[ct][s][1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc[ct][s][1]);
                if constexpr (RPB == 16) {
                    acc[ct][s][2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc[ct][s][2]);
                    acc[ct][s][3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc[ct][s][3]);
                }
            }
        }
    }
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        if (ct > 0 && col0 + 8 * ct >= ncols) break;   // block-uniform
        if (ct > 0) __syncthreads();
#pragma unroll
        for (int q = 0; q < kQ; ++q) {
            const int col = 2 * t + (q & 1), row = 8 * (q >> 1) + g;
            float val;
            if constexpr (WPB == 8) {
                const float u0 = __fadd_rn(acc[ct][0][q], acc[ct][2][q]);
                const float u1 = __fadd_rn(acc[ct][1][q], acc[ct][3][q]);
                val = __fadd_rn(u0, u1);
            } else if constexpr (WPB == 16) {
                val = __fadd_rn(acc[ct][0][q], acc[ct][1][q]);
            } else {
                val = acc[ct][0][q];
            }
            s_part[(col * RPB + row) * (WPB + 1) + wp_hi * 8 + wp_lo] = val;
        }
        __syncthreads();
        for (int idx = tid; idx < 8 * RPB; idx += kThreads) {
            const int row = idx & (RPB - 1), col = idx / RPB;
            if (col0 + 8 * ct + col >= ncols) continue;
            const float* p = s_part + (col * RPB + row) * (WPB + 1);
            float wv[8];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if constexpr (WPB == 8) {
                    wv[w] = p[w];
                } else if constexpr (WPB == 16) {
                    wv[w] = __fadd_rn(p[w], p[8 + w]);
                } else {
                    const float u0 = __fadd_rn(p[w], p[16 + w]);
                    const float u1 = __fadd_rn(p[8 + w], p[24 + w]);
                    wv[w] = __fadd_rn(u0, u1);
                }
            }
            const float r0 = __fadd_rn(__fadd_rn(wv[0], wv[4]), __fadd_rn(wv[2], wv[6]));
            const float r1 = __fadd_rn(__fadd_rn(wv[1], wv[5]), __fadd_rn(wv[3], wv[7]));
            y_base[(int64_t) (col0 + 8 * ct + col) * y_col_stride + row0 + row] = __fadd_rn(r0, r1);
        }
    }
}

/// Rows [RPB * blockIdx.x, + RPB) times columns [8 CT blockIdx.y, + 8 CT) of the Q8_1 activations X (column c's blocks at
/// X + 9 c (n_in / 32) words).
template <int CT, int WPB, int RPB = 16>
__global__ void __launch_bounds__(32 * WPB) mx_mmvq_kernel(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X,
                                                           float* __restrict__ Y, int n_in, int n_out, int ncols) {
    __shared__ float s_part[8 * RPB * (WPB + 1)];
    const int64_t x_col_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<CT, WPB, RPB>(W, X, Y, n_in, ncols, x_col_words, (int64_t) n_out,
                                             (int) blockIdx.x * RPB, (int) blockIdx.y * 8 * CT, (int) threadIdx.x,
                                             s_part);
}

}  // namespace

void native_mxfp8_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 128 != 0) throw std::invalid_argument("native MXFP8 MMVQ requires n_in a positive multiple of 128");
    if (n_out <= 0 || n_out % 16 != 0) throw std::invalid_argument("native MXFP8 MMVQ requires n_out a multiple of 16");
    if (ncols <= 0) throw std::invalid_argument("native MXFP8 MMVQ requires ncols > 0");
    if (!weights || !x_q8_1 || !y || (reinterpret_cast<uintptr_t>(weights) & 3) != 0 ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 || (reinterpret_cast<uintptr_t>(y) & 3) != 0)
        throw std::invalid_argument("native MXFP8 MMVQ: null or misaligned pointer");
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4, nb = n_in / 32;
    const int row_blocks = n_out / 16, y_tiles = (ncols + 8 * ct - 1) / (8 * ct);
    const int sms = device_sms(), blocks = row_blocks * y_tiles;
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const auto go = [&](auto kernel, int warps, int rows) {
        kernel<<<dim3((unsigned) (n_out / rows), (unsigned) y_tiles), 32 * warps, 0, s>>>(w, x, y, n_in, n_out, ncols);
    };
    // few blocks and a long row: more warps a block, so one wave fills the SMs; many or short rows: 8 warps
    const bool long_row = nb >= 128 && sms > 0;
    const bool mid = sms > 0 && ((blocks <= 2 * sms && nb >= 48) || nb >= 96);
    if (ct == 1) {
        if (long_row && blocks <= sms / 4) go(mx_mmvq_kernel<1, 32, 8>, 32, 8);
        else if (long_row && blocks <= sms) go(mx_mmvq_kernel<1, 32>, 32, 16);
        else if (mid) go(mx_mmvq_kernel<1, 16>, 16, 16);
        else go(mx_mmvq_kernel<1, 8>, 8, 16);
    } else if (ct == 2) {
        if (long_row && blocks <= sms) go(mx_mmvq_kernel<2, 32>, 32, 16);
        else if (mid) go(mx_mmvq_kernel<2, 16>, 16, 16);
        else go(mx_mmvq_kernel<2, 8>, 8, 16);
    } else {
        go(mx_mmvq_kernel<4, 8>, 8, 16);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("native MXFP8 MMVQ: ") + cudaGetErrorString(e));
}

}  // namespace qwada::kernels
