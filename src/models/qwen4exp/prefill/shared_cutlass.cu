#include "shared_cutlass.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cutlass/gemm/device/gemm.h>
#include <type_traits>

namespace qwada::prefill::detail {
namespace {
using namespace cutlass::gemm;
using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
constexpr int M = 128, N = 128, WN = 64;
template<int TK>
constexpr int warp_rows = TK == 64 ? 32 : 64;
template<int TK>
using Product = device::Gemm<Half, Row, Half, Col, float, Row, float, cutlass::arch::OpClassTensorOp,
                             cutlass::arch::Sm80, GemmShape<M, N, TK>, GemmShape<warp_rows<TK>, WN, TK>,
                             GemmShape<16, 8, 16>,
                             cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,
                             threadblock::GemmIdentityThreadblockSwizzle<1>, 3>;
template<int TK>
using Core = typename Product<TK>::GemmKernel::Mma;

// Each warp owns both alternating panels. The mainloop updates the accumulator in place
// with two K=16 instructions per panel, preserving the order of both partial sums.
template<class Op>
struct AlternatingMma : Op {
    using Panel = typename Op::FragmentC;
    using FragmentC = cutlass::Array<float, 2 * Panel::kElements>;
    int step = 0;

    __device__ void operator()(FragmentC& dst, const typename Op::TransformedFragmentA& a,
                               const typename Op::TransformedFragmentB& b, const FragmentC& src) {
        const int panel = (step++ / 2) & 1;
        Op::operator()(reinterpret_cast<Panel*>(&dst)[panel], a, b, reinterpret_cast<const Panel*>(&src)[panel]);
    }
};

template<class Policy>
struct AlternatingPolicy : Policy {
    using Operator = AlternatingMma<typename Policy::Operator>;
};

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
    using Policy = std::conditional_t<TK == 64, AlternatingPolicy<typename Base::Policy>, typename Base::Policy>;
    using Mma = threadblock::MmaMultistage<typename Base::Shape, typename Base::IteratorA,
        typename Base::SmemIteratorA, Base::kCacheOpA, Pair<K, F, TK>, typename Base::SmemIteratorB,
        Base::kCacheOpB, float, Row, Policy, Product<TK>::kStages>;
    const int tid = threadIdx.x, warp = cutlass::canonical_warp_idx_sync(), lane = tid % 32;
    typename Base::IteratorA::Params pa{Row(K)};
    typename Base::IteratorA a(pa, const_cast<Half*>(input), {rows, K}, tid, {start, 0});
    Pair<K, F, TK> b(weights, tid, column);
    Mma mma(*reinterpret_cast<typename Mma::SharedStorage*>(buf), tid, warp, lane);
    typename Mma::FragmentC acc;
    acc.clear();
    mma(K / TK, acc, a, b, acc);

    constexpr int WM = warp_rows<TK>;
    constexpr int half = WM * WN / 64;
    static_assert(Mma::FragmentC::kElements == (TK == 64 ? 4 : 2) * half);
    if constexpr (TK == 64) {
#pragma unroll
        for (int i = 0; i < 2 * half; ++i) acc[i] += acc[i + 2 * half];
    }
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
    constexpr int threads = (M / warp_rows<TK>) * (N / WN) * 32;
    paired_swiglu<K, F, TK><<<grid, threads, bytes, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const Half*>(input), reinterpret_cast<const Half*>(weights),
        reinterpret_cast<__half2*>(output), rows);
    return cudaGetLastError() == cudaSuccess;
}
}  // namespace

bool shared_router(Gemm& gm, const uint16_t* input, const uint16_t* router, const uint16_t* gate,
                   float* logits, float* scalar, int rows) {
    using namespace models::qwen4exp;
    using B = cutlass::bfloat16_t;
    using Router = device::Gemm<B, Row, B, Col, float, Row, float, cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm80, GemmShape<128, 128, 64>, GemmShape<64, 64, 32>, GemmShape<16, 8, 16>,
        cutlass::epilogue::thread::LinearCombination<float, 4, float, float, cutlass::epilogue::thread::ScaleType::Nothing>,
        threadblock::GemmIdentityThreadblockSwizzle<1>, 3>;
    const int k = active_shape().embd, e = active_shape().n_expert;
    const bool single = !shape_is_flash() && rows >= 32767;
    constexpr int tile = 8192;
    for (int i = 0; i < rows; i += tile) {
        const int count = rows - i < tile ? rows - i : tile;
        const auto* x = input + i * k;
        auto* y = logits + i * e;
        if (single) {
            gm.bf16(x, router, y, count, e, k);
        } else {
            // Two warp groups accumulate alternating panels and add their FP32 sums.
            Router::Arguments args({count, e, k}, {reinterpret_cast<const B*>(x), k},
                                   {reinterpret_cast<const B*>(router), k}, {y, e}, {y, e}, {});
            Router op;
            if (op(args, nullptr, static_cast<cudaStream_t>(gm.stream())) != cutlass::Status::kSuccess) return false;
        }
        gm.bf16(x, gate, scalar + i, count, 1, k);
    }
    return true;
}

bool shared_cutlass(const uint16_t* input, const uint16_t* weights, uint16_t* output, int rows, void* stream) {
    using namespace models::qwen4exp;
    const auto run = shape_is_flash() ? launch<kFlash.embd, kFlash.ff, 64> : launch<kA3b.embd, kA3b.ff, 32>;
    return run(input, weights, output, rows, stream);
}

}  // namespace qwada::prefill::detail
