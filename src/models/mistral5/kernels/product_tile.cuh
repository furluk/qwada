// src/models/mistral5/kernels/product_tile.cuh - a block's tile of a product of BF16 rows and a BF16 matrix, for the kernels that
// take the step behind the product along.
#pragma once

#include "kernels/cuda/cutlass_project.cuh"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace qwada::models::mistral5 {
using B16 = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
constexpr int N = 128, TK = 32, kThreads = 128;

// A block's M rows by N columns, a warp's WM by 64 of them. kTwoSums: the even and the odd panels of TK inputs are summed apart.
template <int M_, int WM_, bool kTwoSums_>
struct Tile {
    static constexpr int M = M_, WM = WM_, WN = 64;
    static constexpr bool kTwoSums = kTwoSums_;
    using Mma = typename cutlass::gemm::device::Gemm<B16, Row, B16, Col, float, Row, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
                                      cutlass::gemm::GemmShape<M, N, TK>, cutlass::gemm::GemmShape<WM, WN, TK>,
                                      cutlass::gemm::GemmShape<16, 8, 16>,
                                      cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,
                                      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>, 3>::GemmKernel::Mma;
    using Sums = typename Mma::FragmentC;
    static constexpr size_t kShared = sizeof(typename Mma::SharedStorage);
    static_assert((M / WM) * (N / WN) * 32 == kThreads && kShared <= 48 * 1024);
};
using OneSum = Tile<128, 64, false>;
using TwoSums = Tile<64, 32, true>;

// The block's tile of the grid (columns, rows). The blocks go through the output by bands of row tiles, a column tile after the
// other, so that those which run together share their operands: a whole matrix for each row tile would not stay in the cache.
struct At {
    int col, row;
};
__device__ __forceinline__ At tile_at() {
    constexpr int kBand = 16;
    const int cols = gridDim.x, i = blockIdx.y * cols + blockIdx.x, band = i / (kBand * cols) * kBand, in = i - band * cols;
    const int rows = min(kBand, (int) gridDim.y - band);
    return {in / rows, band + in % rows};
}

template <class T>
__device__ __forceinline__ void product(char* buf, At at, const uint16_t* x, const uint16_t* w, int rows, int cols, int k,
                                        typename T::Sums& acc) {
    using Mma = typename T::Mma;
    const int tid = threadIdx.x;
    typename Mma::IteratorA::Params pa{Row(k)};
    typename Mma::IteratorB::Params pb{Col(k)};
    typename Mma::IteratorA a(pa, reinterpret_cast<B16*>(const_cast<uint16_t*>(x)), {rows, k}, tid, {at.row * T::M, 0});
    typename Mma::IteratorB b(pb, reinterpret_cast<B16*>(const_cast<uint16_t*>(w)), {k, cols}, tid, {0, at.col * N});
    prefill::detail::project<Mma, T::kTwoSums>(buf, tid, tid >> 5, tid & 31, k, a, b, acc);
}

// body(row, column, v0, v1) for the lane's column pairs, both counted in the block's tile.
template <class T, class Body>
__device__ __forceinline__ void pairs(const typename T::Sums& acc, const Body& body) {
    constexpr int WM = T::WM, WN = T::WN, kGroups = T::M / WM;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int j = 0; j < WN / 8; ++j)
#pragma unroll
        for (int m = 0; m < WM / 16; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int i = (j * (WM / 16) + m) * 4 + h * 2;
                body(warp % kGroups * WM + m * 16 + (lane >> 2) + h * 8, warp / kGroups * WN + j * 8 + (lane & 3) * 2, acc[i], acc[i + 1]);
            }
}

inline unsigned tiles_of(int rows, int m) { return (unsigned) ((rows + m - 1) / m); }

}  // namespace qwada::models::mistral5
