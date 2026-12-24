// src/models/qwen4exp/kernels/qsa_mid.cu - see include/qwada/models/qwen4exp/kernels/qsa_mid.hpp.
//
// Its own translation unit: dense_tc.cu's device code without its host side.  Built WITHOUT fast math, like it.
#define FZ_DEV_ONLY
#include "dense_tc.cu"
#include "qwada/models/qwen4exp/kernels/qsa_mid.hpp"
#include "qwada/models/qwen4exp/shape.hpp"
#include "smem_opt_in.cuh"

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace qwada::kernels {
namespace {

// Spread Q8_0 rows across shared banks while keeping shared row starts sector-aligned.
template<int TYPE, int K>
constexpr int row_pad = TYPE == 8 && K != 0 ? 32 : 0;

#if defined(__CUDA_ARCH__)
// dense_tc_tile_block over the tiles of one half: the block's tile i is the half's tile j = blk + i * nblk, which is
// the projection's tile 32 (j / 16) + 16 half + j % 16; every step of a tile is dense_tc_tile_block's.  Two tiles in
// flight per block.  early: the dependents are let in at the start, else once the last tile is read.
template<int TYPE, int K>
__device__ __forceinline__ void qproj_half_block(int blk, int nblk, int half, bool early, uint8_t* smem,
                                                 const uint8_t* __restrict__ w, const uint8_t* __restrict__ x,
                                                 float* __restrict__ y, int n_in, int n_out, int ncols) {
    constexpr int NS = 2;
    constexpr int SB = Fmt<TYPE>::SB;
    constexpr int pad = row_pad<TYPE, K>;
    static_assert(K % 512 == 0 && K <= 6 * 512);
    if constexpr (K) n_in = K;
    float* red = reinterpret_cast<float*>(smem + 128);   // [warp][row][column]
    uint8_t* slots = smem + 128 + 8 * 16 * kMaxCols * 4;
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hb = wp & 3, n = hb & 1;
    const int nchunk = n_in / 512, nb32 = n_in / 32;
    const int row_bytes = (n_in / 256) * SB, rs = row_bytes + pad, ts = 16 * rs;
    const int ntiles = n_out / 32;   // the half's tiles
    const int mine = blk < ntiles ? (ntiles - 1 - blk) / nblk + 1 : 0;
    if (early) pdl_launch_dependents();
    auto tile_of = [&](int i) {
        const int j = blk + i * nblk;
        return 32 * (j / 16) + 16 * half + j % 16;
    };
    // tile i into slot i % NS (whole tiles: n_out is a multiple of 16)
    auto issue = [&](int i) {
        const int tile = tile_of(i);
        uint8_t* dst = slots + (i % NS) * ts;
        const uint8_t* src = w + (size_t) tile * 16 * row_bytes;
        if constexpr (pad) {
            // Distribute the entire tile in contiguous vectors, skipping the padding on write.
#pragma unroll 1
            for (int q = tid; q < row_bytes; q += 256) {
                const int row = q / (row_bytes / 16);
                stage_bytes(dst + 16 * q + row * pad, src + 16 * q, 16, 0, 1);
            }
        } else {
            stage_bytes(dst, src, ts, tid, 256);
        }
    };
    if (0 < mine) issue(0);
    stage_commit();
    if (1 < mine) issue(1);
    stage_commit();
    __syncthreads();   // every thread's copies are issued: the run of groups is the same in every thread
    pdl_wait();
    // The input fragments are common to every tile this block owns.
    constexpr int pairs = K / 1024;
    constexpr bool full_pairs = K && K % 1024 == 0;
    XFrag xs[3];
    if constexpr (K) {
#pragma unroll
        for (int j = 0; j < (full_pairs ? pairs : 3); ++j) {
            const int c = (wp >> 2) + 2 * j;
            if (c < nchunk) pair_xfrag(xs[j], c, hb, g, t, x, nb32, ncols);
        }
    }
    for (int i = 0; i < mine; ++i) {
        const int row0 = tile_of(i) * 16;
        stage_wait_ahead();   // slot i is in; slot i + 1's copies may still be moving
        __syncthreads();
        const uint8_t* slot = slots + (size_t) (i % NS) * ts;
        const uint8_t* rowA = slot + g * rs;
        const uint8_t* rowB = slot + (g + 8) * rs;
        float acc[4] = {};
        if constexpr (full_pairs) {
            // Every warp owns the same number of chunks, with no partial pair to check.
#pragma unroll
            for (int j = 0; j < pairs; ++j) {
                const int c = (wp >> 2) + 2 * j;
                const int off = (2 * c + (hb >> 1)) * SB;
                const uint8_t* const p[2] = {rowA + off, rowB + off};
                half_sb_terms<TYPE>(acc, p, n, t, xs[j], 0, 0, 0, 0);
            }
        } else if constexpr (K) {
            pair_terms_xr<TYPE>(acc, rowA, rowB, wp, hb, n, t, nchunk, xs, nullptr);
        } else {
            pair_terms<TYPE>(acc, rowA, rowB, wp, hb, n, g, t, x, nb32, nchunk, ncols, nullptr);
        }
        float2* rw = reinterpret_cast<float2*>(red + wp * 16 * kMaxCols);
        rw[lane] = make_float2(acc[0], acc[1]);
        rw[32 + lane] = make_float2(acc[2], acc[3]);
        if (!early && i == mine - 1) pdl_launch_dependents();
        __syncthreads();   // the slot is read and the warp sums are in
        if (i + NS < mine) issue(i + NS);
        stage_commit();
        if (tid < 16 * kMaxCols) {
            const int row = tid / kMaxCols, col = tid % kMaxCols;
            if (col < ncols) {
                const float* rr = red + row * kMaxCols + col;
                constexpr int WS = 16 * kMaxCols;   // one warp's sums
                const float v = ((rr[0] + rr[4 * WS]) + (rr[WS] + rr[5 * WS])) +
                                ((rr[2 * WS] + rr[6 * WS]) + (rr[3 * WS] + rr[7 * WS]));
                y[(size_t) col * n_out + row0 + row] = v;
            }
        }
        // The next tile waits at the slot barrier before overwriting the sums.
    }
    stage_wait_all();
    if (!early && mine == 0) pdl_launch_dependents();
}
#endif

template<int TYPE, int K>
__global__ void __launch_bounds__(256) qproj_half_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ x,
                                                         float* __restrict__ y, int n_in, int n_out, int ncols, int half) {
#if defined(__CUDA_ARCH__)
    extern __shared__ __align__(128) uint8_t smem_qh[];
    qproj_half_block<TYPE, K>((int) blockIdx.x, (int) gridDim.x, half, half == 1, smem_qh, w, x, y, n_in, n_out, ncols);
#endif
}

int sb_of(int type) {
    switch (type) {
        case 8: return Fmt<8>::SB;
        case 12: return Fmt<12>::SB;
        case 13: return Fmt<13>::SB;
        case 14: return Fmt<14>::SB;
        case 23: return Fmt<23>::SB;
        case 11: return Fmt<11>::SB;
        case 42: return Fmt<42>::SB;
        default: return 0;
    }
}

int sms_now() {
    int dev = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    return sms > 0 ? sms : 1;
}

template<int TYPE, int K = 0>
void launch_half(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, int half, int blocks,
                 cudaStream_t s) {
    const int smem = 128 + 8 * 16 * kMaxCols * 4 + 2 * 16 * ((n_in / 256) * Fmt<TYPE>::SB + row_pad<TYPE, K>);
    static std::atomic<bool> attr[64];
    const int dev = opt_in_device("qsa_qproj_half");
    if (!attr[dev].load(std::memory_order_acquire)) {
        opt_in_check(cudaFuncSetAttribute(qproj_half_kernel<TYPE, K>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024),
                     "qsa_qproj_half");
        attr[dev].store(true, std::memory_order_release);
    }
    const int ntiles = n_out / 32;
    // the gate half's share of the SMs leaves the attention's selection and chunk blocks the rest
    int grid = blocks > 0 ? blocks : half == 0 ? sms_now() : (3 * sms_now() + 4) / 8;
    if (grid > ntiles) grid = ntiles;
    launch_pdl(qproj_half_kernel<TYPE, K>, dim3((unsigned) grid), dim3(256), (size_t) smem, s, (const uint8_t*) w,
               (const uint8_t*) x, y, n_in, n_out, ncols, half);
}

}  // namespace

bool qsa_qproj_half_supported(int type, const void* w, int n_in, int n_out) {
    if (!(dense_tc_mask() & 8) || !dense_tc_supported(type, n_in, n_out, w) || !dense_tc_type_on(type)) return false;
    const int sb = sb_of(type);
    if (sb == 0 || n_in % 512 != 0 || n_out % 512 != 0 || ((uintptr_t) w & 15) != 0) return false;
    // dense_tc's whole-tile layout for this shape: more tiles than SMs (not the one-tile path), two tiles in 90 KB; and
    // SMs enough for the gate half's share beside the attention
    const int sms = sms_now();
    return sms >= 128 && (n_out + 15) / 16 > sms && 2 * 16 * (n_in / 256) * sb <= 90 * 1024;
}

void qsa_qproj_half(int type, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, int half,
                    int blocks, void* stream) {
    if (!qsa_qproj_half_supported(type, w, n_in, n_out) || ncols < 1 || ncols > kMaxCols || (half != 0 && half != 1) ||
        ((uintptr_t) x & 3) != 0) {
        qwada::log::error("qwada", "qsa_qproj_half: type %d n_in %d n_out %d ncols %d not supported", type, n_in, n_out,
                           ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    using qwada::models::qwen4exp::kA3b;
    using qwada::models::qwen4exp::kFlash;
    switch (type) {
        case 8:
            if (n_in == kA3b.embd && n_out == 2 * kA3b.value())
                launch_half<8, kA3b.embd>(w, x, y, n_in, n_out, ncols, half, blocks, s);
            else
                launch_half<8>(w, x, y, n_in, n_out, ncols, half, blocks, s);
            break;
        case 12: launch_half<12>(w, x, y, n_in, n_out, ncols, half, blocks, s); break;
        case 13: launch_half<13>(w, x, y, n_in, n_out, ncols, half, blocks, s); break;
        case 14:
            if (n_in == kFlash.embd && n_out == 2 * kFlash.value())
                launch_half<14, kFlash.embd>(w, x, y, n_in, n_out, ncols, half, blocks, s);
            else
                launch_half<14>(w, x, y, n_in, n_out, ncols, half, blocks, s);
            break;
        case 23: launch_half<23>(w, x, y, n_in, n_out, ncols, half, blocks, s); break;
        case 11: launch_half<11>(w, x, y, n_in, n_out, ncols, half, blocks, s); break;
        default: launch_half<42>(w, x, y, n_in, n_out, ncols, half, blocks, s); break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        qwada::log::error("qwada", "qsa_qproj_half: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace qwada::kernels
