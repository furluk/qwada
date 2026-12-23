#include "hc_cutlass.hpp"
#include "qwada/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>
#include <cutlass/gemm/device/gemm.h>

namespace qwada::prefill::detail {
namespace {
using namespace cutlass::gemm;
using Bf = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;

// Present down and injection as adjacent columns without packing the two matrices.
// The unused columns of the last tile repeat valid injection rows and are never stored.
template<class Base, int TK>
struct Weights {
    using Element = Bf;
    using AccessType = typename Base::IteratorB::AccessType;
    using ThreadMap = typename Base::IteratorB::ThreadMap;
    static constexpr int kAccessesPerVector = 1;
    static_assert(ThreadMap::Iterations::kContiguous == 1 && ThreadMap::kElementsPerAccess == 8);

    const Bf* ptr[ThreadMap::Iterations::kStrided];
    int offset, index = 0;
    bool enabled = true;

    __device__ Weights(const Bf* down, const Bf* inject, int width, int rank, int col, int tid) {
        const auto pos = ThreadMap::initial_offset(tid);
        offset = pos.contiguous();
#pragma unroll
        for (int j = 0; j < ThreadMap::Iterations::kStrided; ++j) {
            const int p = col + pos.strided() + j * ThreadMap::Delta::kStrided;
            ptr[j] = p < rank ? down + p * width : inject + (p & 3) * width;
        }
    }
    __device__ void set_iteration_index(int i) { index = i; }
    __device__ void operator++() { ++index; }
    __device__ void clear_mask(bool clear) { enabled &= !clear; }
    __device__ bool valid() const { return enabled; }
    __device__ void add_tile_offset(cutlass::MatrixCoord delta) { offset += delta.row() * TK; }
    __device__ const AccessType* get() const { return reinterpret_cast<const AccessType*>(ptr[index] + offset); }
};

constexpr int M = 64;
template<int N, int TK, int WM, int WN, int Stages>
struct Tile {
    using Product = device::Gemm<Bf, Row, Bf, Col, float, Row, float, cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm80, GemmShape<M, N, TK>, GemmShape<WM, WN, TK>, GemmShape<16, 8, 16>,
        cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,
        threadblock::GemmIdentityThreadblockSwizzle<1>, Stages>;
    using Base = typename Product::GemmKernel::Mma;
    using Mma = threadblock::MmaMultistage<typename Base::Shape, typename Base::IteratorA,
        typename Base::SmemIteratorA, Base::kCacheOpA, Weights<Base, TK>, typename Base::SmemIteratorB,
        Base::kCacheOpB, float, Row, typename Base::Policy, Stages>;
    static_assert(WM % 16 == 0 && WN % 16 == 0 && N % WN == 0 && M % WM == 0);
};

__device__ __forceinline__ uint16_t activate(float a) {
    const float x = a * 0.25f;
    const uint32_t u = __float_as_uint(x / (1.0f + __expf(-x)));
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

template<int N, int TK, int WM, int WN, int Stages>
__global__ void hc_project(const Bf* x, const Bf* down, const Bf* inject, int rows, int width, int rank,
                           uint16_t* lo16, float* inj) {
    using T = Tile<N, TK, WM, WN, Stages>;
    using Mma = typename T::Mma;
    extern __shared__ __align__(16) char buf[];
    const int start = blockIdx.y * M, col = blockIdx.x * N;
    const int tid = threadIdx.x, lane = tid % 32, warp = cutlass::canonical_warp_idx_sync();
    typename Mma::IteratorA::Params pa{Row(width)};
    typename Mma::IteratorA a(pa, const_cast<Bf*>(x), {rows, width}, tid, {start, 0});
    Weights<typename T::Base, TK> b(down, inject, width, rank, col, tid);
    Mma mma(*reinterpret_cast<typename Mma::SharedStorage*>(buf), tid, warp, lane);
    typename Mma::FragmentC acc;
    acc.clear();
    mma(width / TK, acc, a, b, acc);

    // Each lane holds two adjacent columns in each half of an m16n8 fragment.
#pragma unroll
    for (int m = 0; m < WM / 16; ++m) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = start + warp % (M / WM) * WM + m * 16 + lane / 4 + h * 8;
            if (row >= rows) continue;
#pragma unroll
            for (int j = 0; j < WN / 8; ++j) {
                const int p = col + warp / (M / WM) * WN + j * 8 + 2 * (lane % 4);
                const int i = (j * (WM / 16) + m) * 4 + 2 * h;
                if (p < rank)
                    reinterpret_cast<ushort2*>(lo16)[(row * rank + p) / 2] =
                        make_ushort2(activate(acc[i]), activate(acc[i + 1]));
                else if (p < rank + 4)
                    reinterpret_cast<float2*>(inj)[row * 2 + (p - rank) / 2] = make_float2(acc[i], acc[i + 1]);
            }
        }
    }
}

template<int N, int TK, int WM, int WN, int Stages>
bool launch(const uint16_t* x, const uint16_t* down, const uint16_t* inject, uint16_t* lo16, float* inj,
            int rows, void* stream) {
    using Mma = typename Tile<N, TK, WM, WN, Stages>::Mma;
    constexpr size_t bytes = sizeof(typename Mma::SharedStorage);
    constexpr int threads = (M / WM) * (N / WN) * 32;
    if constexpr (bytes > 48 * 1024) {
        if (cudaFuncSetAttribute(hc_project<N, TK, WM, WN, Stages>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) bytes) != cudaSuccess) return false;
    }
    const auto& shape = models::qwen4exp::active_shape();
    const dim3 grid((shape.lr + 4 + N - 1) / N, (rows + M - 1) / M);
    hc_project<N, TK, WM, WN, Stages><<<grid, threads, bytes, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const Bf*>(x), reinterpret_cast<const Bf*>(down), reinterpret_cast<const Bf*>(inject),
        rows, shape.hc_dim(), shape.lr, lo16, inj);
    return cudaGetLastError() == cudaSuccess;
}
}  // namespace

bool hc_cutlass(const uint16_t* input, const uint16_t* down, const uint16_t* inject, uint16_t* lo16, float* inj,
                int rows, void* stream) {
    if (models::qwen4exp::shape_is_flash())
        return launch<112, 64, 16, 112, 3>(input, down, inject, lo16, inj, rows, stream);
    return launch<96, 32, 32, 48, 4>(input, down, inject, lo16, inj, rows, stream);
}

}  // namespace qwada::prefill::detail
