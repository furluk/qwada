#include "shared_cutlass.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cutlass/gemm/device/gemm.h>

namespace qwada::prefill::detail {
namespace {
using namespace cutlass::gemm;
using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
constexpr int M = 128, N = 128, WM = 64, WN = 64;
constexpr int threads = (M / WM) * (N / WN) * 32;
template<int TK>
using Product = device::Gemm<Half, Row, Half, Col, float, Row, float, cutlass::arch::OpClassTensorOp,
                             cutlass::arch::Sm80, GemmShape<M, N, TK>, GemmShape<WM, WN, 32>, GemmShape<16, 8, 16>,
                             cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,
                             threadblock::GemmIdentityThreadblockSwizzle<1>, 3>;
template<int TK>
using Core = typename Product<TK>::GemmKernel::Mma;

// Each warp consumes corresponding gate and up channels in opposite halves of its tile.
template<int K, int F, int TK>
struct Pair {
    using Base = Core<TK>;
    using Element = Half;
    using AccessType = typename Base::IteratorB::AccessType;
    using ThreadMap = typename Base::IteratorB::ThreadMap;
    static constexpr int kAccessesPerVector = 1;
    static_assert(ThreadMap::Iterations::kContiguous == 1);
    static_assert(ThreadMap::kElementsPerAccess == 8 && K % TK == 0 && F % (N / 2) == 0);

    const Half* ptr;
    int first;
    int index = 0;
    bool enabled = true;

    __device__ Pair(const Half* weights, int tid, int column) {
        const auto pos = ThreadMap::initial_offset(tid);
        first = pos.strided();
        ptr = weights + column * K + pos.contiguous();
    }
    __device__ void set_iteration_index(int i) { index = i; }
    __device__ void operator++() { ++index; }
    __device__ void clear_mask(bool clear) { enabled &= !clear; }
    __device__ bool valid() const { return enabled; }
    __device__ void add_tile_offset(cutlass::MatrixCoord offset) { ptr += offset.row() * TK; }
    __device__ const AccessType* get() const {
        const int n = first + index * ThreadMap::Delta::kStrided;
        const int row = n / WN * (WN / 2) + n % (WN / 2) + (n % WN >= WN / 2 ? F : 0);
        return reinterpret_cast<const AccessType*>(ptr + row * K);
    }
};

__device__ __forceinline__ __half activate(float g, float u) {
    const float v = g / (1.0f + __expf(-g)) * u;
    return __float2half_rn(isnan(v) ? v : fminf(fmaxf(v, -65504.0f), 65504.0f));
}

template<int K, int F, int TK>
__device__ __forceinline__ void paired_tile(const Half* input, const Half* weights, __half2* output, int rows,
                                           int start, int column, char* buf) {
    using Base = Core<TK>;
    using Mma = threadblock::MmaMultistage<typename Base::Shape, typename Base::IteratorA,
        typename Base::SmemIteratorA, Base::kCacheOpA, Pair<K, F, TK>, typename Base::SmemIteratorB,
        Base::kCacheOpB, float, Row, typename Base::Policy, Product<TK>::kStages>;
    const int tid = threadIdx.x, warp = cutlass::canonical_warp_idx_sync(), lane = tid % 32;
    typename Base::IteratorA::Params pa{Row(K)};
    typename Base::IteratorA a(pa, const_cast<Half*>(input), {rows, K}, tid, {start, 0});
    Pair<K, F, TK> b(weights, tid, column);
    Mma mma(*reinterpret_cast<typename Mma::SharedStorage*>(buf), tid, warp, lane);
    typename Mma::FragmentC acc;
    acc.clear();
    mma(K / TK, acc, a, b, acc);

    // Sum alternating panels before activation when the reference uses two partial products.
    if constexpr (TK == 64) {
        static_assert(sizeof(typename Mma::SharedStorage) >= M * N * sizeof(float));
        __syncthreads();
        auto* sums = reinterpret_cast<float*>(buf);
        if (tid >= threads) {
#pragma unroll
            for (int i = 0; i < Mma::FragmentC::kElements; ++i) sums[i * threads + tid - threads] = acc[i];
        }
        __syncthreads();
        if (tid >= threads) return;
#pragma unroll
        for (int i = 0; i < Mma::FragmentC::kElements; ++i) acc[i] += sums[i * threads + tid];
    }
    constexpr int half = WM * WN / 64;
    static_assert(Mma::FragmentC::kElements == 2 * half);
#pragma unroll
    for (int m = 0; m < WM / 16; ++m) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int row = start + warp % (M / WM) * WM + m * 16 + lane / 4 + k * 8;
            if (row >= rows) continue;
#pragma unroll
            for (int n = 0; n < WN / 16; ++n) {
                const int p = column / 2 + warp / (M / WM) * (WN / 4) + n * 4 + lane % 4;
                const int i = (n * (WM / 16) + m) * 4 + 2 * k;
                output[row * (F / 2) + p] = __halves2half2(activate(acc[i], acc[i + half]),
                                                          activate(acc[i + 1], acc[i + half + 1]));
            }
        }
    }
}

template<int K, int F, int TK>
__global__ void paired_swiglu(const Half* input, const Half* weights, __half2* output, int rows) {
    extern __shared__ __align__(16) char buf[];
    paired_tile<K, F, TK>(input, weights, output, rows, blockIdx.y * M, blockIdx.x * (N / 2), buf);
}

template<int K, int F, int TK>
bool launch(const uint16_t* input, const uint16_t* weights, uint16_t* output, int rows, void* stream) {
    constexpr size_t bytes = sizeof(typename Core<TK>::SharedStorage);
    if constexpr (bytes > 48 * 1024) {
        if (cudaFuncSetAttribute(paired_swiglu<K, F, TK>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) bytes) != cudaSuccess) return false;
    }
    const dim3 grid(F / (N / 2), (rows + M - 1) / M);
    paired_swiglu<K, F, TK><<<grid, threads * (TK / 32), bytes, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const Half*>(input), reinterpret_cast<const Half*>(weights),
        reinterpret_cast<__half2*>(output), rows);
    return cudaGetLastError() == cudaSuccess;
}
}  // namespace

bool shared_cutlass(const uint16_t* input, const uint16_t* weights, uint16_t* output, int rows, void* stream) {
    using namespace models::qwen4exp;
    const auto run = shape_is_flash() ? launch<kFlash.embd, kFlash.ff, 64> : launch<kA3b.embd, kA3b.ff, 32>;
    return run(input, weights, output, rows, stream);
}

}  // namespace qwada::prefill::detail
