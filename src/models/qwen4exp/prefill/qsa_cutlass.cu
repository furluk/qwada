#include "qsa_cutlass.hpp"
#include "qwada/models/qwen4exp/kernels/mrope.hpp"
#include "qwada/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>
#include "kernels/cuda/cutlass_project.cuh"

namespace qwada::prefill::detail {
namespace {
using namespace cutlass::gemm;
using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
constexpr int M = 64, N = 256, WM = 32;
static_assert(models::qwen4exp::kA3b.embd % 128 == 0 && models::qwen4exp::kFlash.embd % 128 == 0,
              "the query loop consumes four complete K panels");

template<bool TwoSums>
struct Tile {
    // A single accumulator can cover twice as many columns per warp.
    static constexpr int WN = TwoSums ? 64 : 128;
    static constexpr int threads = (M / WM) * (N / WN) * 32;
    using Product = device::Gemm<Half, Row, Half, Col, float, Row, float, cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm80, GemmShape<M, N, 32>, GemmShape<WM, WN, 32>, GemmShape<16, 8, 16>,
        cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,
        threadblock::GemmIdentityThreadblockSwizzle<1>, 3>;
    using Base = typename Product::GemmKernel::Mma;
    // Retain asynchronous copies with a two-stage operand buffer.
    using Mma = threadblock::MmaMultistage<typename Base::Shape, typename Base::IteratorA,
        typename Base::SmemIteratorA, Base::kCacheOpA, typename Base::IteratorB, typename Base::SmemIteratorB,
        Base::kCacheOpB, float, Row, typename Base::Policy, TwoSums ? 3 : 2>;
    static constexpr size_t bytes = sizeof(typename Mma::SharedStorage) + 8 * M * sizeof(float);
    static_assert(Mma::FragmentC::kElements == WM * WN / 32);
};
static_assert(sizeof(SplitMma<Tile<true>::Mma>::SharedStorage) <= sizeof(Tile<true>::Mma::SharedStorage));

// All heads of a token use the same rotary pairs.
__device__ __forceinline__ void rotary_pair(int i, float* angles, int rows, int pos0, float theta_scale,
                                             kernels::RopeKernelArgs k, const int32_t* mtab, kernels::RopeTab table) {
    if (i >= rows * 32) return;
    const int pair = i % 32, pos = kernels::mrope_pos(mtab, pos0 + i / 32, pair);
    float c, s;
    if (!kernels::rope_tab_cs(table, pos, pair, c, s)) {
        const float theta = (float) pos * powf(theta_scale, (float) pair);
        kernels::rope_scaled_angle(theta, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
                                   pair, c, s);
    }
    angles[i] = c;
    angles[rows * 32 + i] = s;
}

__global__ void rotary(float* angles, int rows, int pos0, float theta_scale, kernels::RopeKernelArgs k,
                       const int32_t* mtab, kernels::RopeTab table) {
    rotary_pair(blockIdx.x * blockDim.x + threadIdx.x, angles, rows, pos0, theta_scale, k, mtab, table);
}

__device__ __forceinline__ float square(float v) { return __fmul_rn(v, v); }

template<bool TwoSums>
__device__ __forceinline__ void query_tile(unsigned tile, unsigned band, char* buf, const Half* x,
                                            const Half* weights, const float* norm, float* qf, float* q,
                            const float* angles, int rows, int width, int heads, float eps) {
    using Mma = typename Tile<TwoSums>::Mma;
    constexpr int WN = Tile<TwoSums>::WN;
    const int start = tile * M, col = band * N;
    const int tid = threadIdx.x, lane = tid % 32, warp = cutlass::canonical_warp_idx_sync();
    typename Mma::IteratorA::Params pa{Row(width)};
    typename Mma::IteratorB::Params pb{Col(width)};
    typename Mma::IteratorA a(pa, const_cast<Half*>(x), {rows, width}, tid, {start, 0});
    typename Mma::IteratorB b(pb, const_cast<Half*>(weights), {width, heads * 2 * N}, tid, {0, col});
    typename Mma::FragmentC acc;
    project<Mma, TwoSums, true>(buf, tid, warp, lane, width, a, b, acc);

    const int r0 = warp % (M / WM) * WM + lane / 4, group = lane % 4, c0 = warp / (M / WM) * WN;
    auto value = [&](int m, int h, int j, int l) { return acc[(j * (WM / 16) + m) * 4 + h * 2 + l]; };
    // Odd blocks write the gates at the offsets consumed by attention.
    if (band & 1) {
#pragma unroll
        for (int m = 0; m < WM / 16; ++m) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = start + r0 + m * 16 + h * 8;
                if (row >= rows) continue;
#pragma unroll
                for (int j = 0; j < WN / 8; ++j) {
                    const int d = col + c0 + j * 8 + 2 * group;
                    *reinterpret_cast<float2*>(qf + row * heads * 2 * N + d) =
                        make_float2(value(m, h, j, 0), value(m, h, j, 1));
                }
            }
        }
        return;
    }

    // Reproduce block_sum's XOR tree. Each lane has pairs spaced eight columns apart.
    float* sums = reinterpret_cast<float*>(buf + sizeof(typename Mma::SharedStorage));
#pragma unroll
    for (int m = 0; m < WM / 16; ++m) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int j = 0; j < WN / 8; j += 4) {
                float part[2];
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    float v = (square(value(m, h, j, l)) + square(value(m, h, j + 2, l))) +
                              (square(value(m, h, j + 1, l)) + square(value(m, h, j + 3, l)));
                    v += __shfl_xor_sync(0xffffffffu, v, 2, 4);
                    v += __shfl_xor_sync(0xffffffffu, v, 1, 4);
                    part[l] = v;
                }
                if (group == 0)
                    sums[(c0 / 32 + j / 4) * M + r0 + m * 16 + h * 8] = part[0] + part[1];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < WM / 16; ++m) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = r0 + m * 16 + h * 8, row = start + r;
            if (row >= rows) continue;
            const float* z = sums + r;
            const float ss = ((z[0] + z[4 * M]) + (z[2 * M] + z[6 * M])) +
                             ((z[M] + z[5 * M]) + (z[3 * M] + z[7 * M]));
            const float scale = rsqrtf(ss / N + eps);
            float* out = q + (row * heads + band / 2) * N + c0 + 2 * group;
#pragma unroll
            for (int j = 0; j < WN / 8; ++j) {
                const int d = c0 + j * 8 + 2 * group;
                float v0 = scale * value(m, h, j, 0) * norm[d];
                float v1 = scale * value(m, h, j, 1) * norm[d + 1];
                if (c0 == 0 && j < 8) {
                    if (j >= 4) continue;
                    // Both halves of each pair are local. Match the rotation's rounded second products.
                    const float u0 = scale * value(m, h, j + 4, 0) * norm[d + 32];
                    const float u1 = scale * value(m, h, j + 4, 1) * norm[d + 33];
                    const float2 c = *reinterpret_cast<const float2*>(angles + row * 32 + d);
                    const float2 s = *reinterpret_cast<const float2*>(angles + (rows + row) * 32 + d);
                    *reinterpret_cast<float2*>(out + j * 8 + 32) =
                        make_float2(__fmaf_rn(v0, s.x, __fmul_rn(u0, c.x)), __fmaf_rn(v1, s.y, __fmul_rn(u1, c.y)));
                    v0 = __fmaf_rn(v0, c.x, -__fmul_rn(u0, s.x));
                    v1 = __fmaf_rn(v1, c.y, -__fmul_rn(u1, s.y));
                }
                *reinterpret_cast<float2*>(out + j * 8) = make_float2(v0, v1);
            }
        }
    }
}

template<bool TwoSums>
__global__ void __launch_bounds__(Tile<TwoSums>::threads, TwoSums ? 1 : 2)
project_q(const Half* x, const Half* weights, const float* norm, float* qf, float* q,
          const float* angles, int rows, int width, int heads, float eps) {
    extern __shared__ __align__(16) char buf[];
    const unsigned band = blockIdx.x + blockIdx.z * gridDim.x;
    query_tile<TwoSums>(blockIdx.y, band, buf, x, weights, norm, qf, q, angles, rows, width, heads, eps);
}
}  // namespace

bool qsa_q_cutlass(const uint16_t* input, const uint16_t* weights, const float* norm, float* qf, float* q,
                   float* angles, int rows, int64_t pos0, float eps, const kernels::RopeScaling& scaling,
                   void* stream) {
    const auto& shape = models::qwen4exp::active_shape();
    auto cs = static_cast<cudaStream_t>(stream);
    const bool two_sums = qsa_q_two_sums(rows);
    const auto kernel = two_sums ? project_q<true> : project_q<false>;
    const int threads = two_sums ? Tile<true>::threads : Tile<false>::threads;
    const int bytes = two_sums ? Tile<true>::bytes : Tile<false>::bytes;
    if (bytes > 48 * 1024 &&
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess)
        return false;
    rotary<<<(rows + 7) / 8, 256, 0, cs>>>(angles, rows, (int) pos0, powf((float) scaling.freq_base, -2.f / 64.f),
                                           scaling.kernel_args(64), kernels::mrope_table(), kernels::rope_table_for(scaling));
    if (cudaGetLastError() != cudaSuccess) return false;
    // Keep the wider projection's active weights small by traversing all rows of each head group.
    const int groups = models::qwen4exp::shape_is_flash() ? 2 : 1;
    const dim3 grid(shape.heads * 2 / groups, (rows + M - 1) / M, groups);
    kernel<<<grid, threads, bytes, cs>>>(reinterpret_cast<const Half*>(input), reinterpret_cast<const Half*>(weights),
                                         norm, qf, q, angles, rows, shape.embd, shape.heads, eps);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace qwada::prefill::detail
