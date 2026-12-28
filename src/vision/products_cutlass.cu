// src/vision/products_cutlass.cu - see products.hpp.
#include "products.hpp"

#include <cutlass/gemm/device/gemm.h>

#include "gelu.cuh"

namespace qwada::vision {
namespace {
using namespace cutlass::gemm;
using B16 = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
constexpr int E = 1152, D = 72;
constexpr int M = 64, N = 128, WM = 32, WN = 64, TK = 32, kThreads = (M / WM) * (N / WN) * 32;
using Product = device::Gemm<B16, Row, B16, Col, float, Row, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
                             GemmShape<M, N, TK>, GemmShape<WM, WN, TK>, GemmShape<16, 8, 16>,
                             cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,
                             threadblock::GemmIdentityThreadblockSwizzle<1>, 3>;
using Mma = Product::GemmKernel::Mma;
static_assert(sizeof(Mma::SharedStorage) <= 48 * 1024);

// The block's tile of the product, then body(row, column, v0, v1) for this lane's column pairs; every lane of a warp makes the
// same calls, also for rows and columns past the end.
template <class Body>
__device__ __forceinline__ void tile(char* buf, const B16* x, const B16* w, const float* bias, int rows, int cols, int k, const Body& body) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r0 = blockIdx.y * M, c0 = blockIdx.x * N;
    typename Mma::IteratorA::Params pa{Row(k)};
    typename Mma::IteratorB::Params pb{Col(k)};
    typename Mma::IteratorA a(pa, const_cast<B16*>(x), {rows, k}, tid, {r0, 0});
    typename Mma::IteratorB b(pb, const_cast<B16*>(w), {k, cols}, tid, {0, c0});
    typename Mma::FragmentC acc;
    acc.clear();
    Mma mma(*reinterpret_cast<Mma::SharedStorage*>(buf), tid, warp, lane);
    mma((k + TK - 1) / TK, acc, a, b, acc);
#pragma unroll
    for (int j = 0; j < WN / 8; ++j) {
        const int c = c0 + warp / (M / WM) * WN + j * 8 + (lane & 3) * 2;
        const float b0 = c < cols ? bias[c] : 0.f, b1 = c < cols ? bias[c + 1] : 0.f;
#pragma unroll
        for (int m = 0; m < WM / 16; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int i = (j * (WM / 16) + m) * 4 + h * 2;
                body(r0 + warp % (M / WM) * WM + m * 16 + (lane >> 2) + h * 8, c, acc[i] + b0, acc[i + 1] + b1);
            }
    }
}

enum class Then { gelu, residual, plain };

template <Then S>
__global__ void __launch_bounds__(kThreads) product_k(const B16* x, const B16* w, const float* bias, void* y, int rows, int cols, int k) {
    extern __shared__ __align__(16) char buf[];
    tile(buf, x, w, bias, rows, cols, k, [&](int r, int c, float v0, float v1) {
        if (r >= rows || c >= cols) return;
        const size_t at = (size_t) r * cols + c;
        if constexpr (S == Then::gelu) {
            *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(y) + at) = __floats2bfloat162_rn(gelu_tanh(v0), gelu_tanh(v1));
        } else {
            float2* to = reinterpret_cast<float2*>(static_cast<float*>(y) + at);
            if constexpr (S == Then::residual) {
                const float2 old = *to;
                v0 += old.x;
                v1 += old.y;
            }
            *to = make_float2(v0, v1);
        }
    });
}

__global__ void __launch_bounds__(kThreads) qkv_k(const B16* x, const B16* w, const float* bias, const float* rope, __half* q, __half* k,
                                                  __half* v, int n, int first, int rows) {
    extern __shared__ __align__(16) char buf[];
    tile(buf, x, w, bias, rows, 3 * E, E, [&](int r, int p, float v0, float v1) {
        // the pair's other half is two lanes on
        const float u0 = __shfl_xor_sync(0xffffffffu, v0, 2), u1 = __shfl_xor_sync(0xffffffffu, v1, 2);
        if (r >= rows) return;
        const int part = p / E, head = p % E / D, c = qkv_column(p) % D, j = c % (D / 2);
        const size_t t = first + r;
        if (part < 2) {
            const float4 cs = *reinterpret_cast<const float4*>(rope + (t * (D / 2) + j) * 2);   // cos, sin of pairs j and j + 1
            if (c < D / 2) {
                v0 = v0 * cs.x - u0 * cs.y;
                v1 = v1 * cs.z - u1 * cs.w;
            } else {
                v0 = u0 * cs.y + v0 * cs.x;
                v1 = u1 * cs.w + v1 * cs.z;
            }
        }
        __half* to = part == 0 ? q : part == 1 ? k : v;
        *reinterpret_cast<__half2*>(to + ((size_t) head * n + t) * D + c) = __floats2half2_rn(v0, v1);
    });
}

dim3 grid(int rows, int cols) { return dim3((cols + N - 1) / N, (rows + M - 1) / M); }

template <Then S>
bool launch(const Products& p, const __nv_bfloat16* x, const __nv_bfloat16* w, const float* bias, void* y, int rows, int cols, int k) {
    product_k<S><<<grid(rows, cols), kThreads, sizeof(Mma::SharedStorage), p.stream>>>(
        reinterpret_cast<const B16*>(x), reinterpret_cast<const B16*>(w), bias, y, rows, cols, k);
    return cudaGetLastError() == cudaSuccess;
}
}  // namespace

size_t Products::scratch_bytes(size_t) { return 0; }

bool Products::qkv(const __nv_bfloat16* x, const __nv_bfloat16* w, const float* bias, const float* rope, __half* q, __half* k,
                   __half* v, int n, int first, int rows) const {
    static_assert(3 * E % N == 0 && E % TK == 0);
    qkv_k<<<grid(rows, 3 * E), kThreads, sizeof(Mma::SharedStorage), stream>>>(
        reinterpret_cast<const B16*>(x), reinterpret_cast<const B16*>(w), bias, rope, q, k, v, n, first, rows);
    return cudaGetLastError() == cudaSuccess;
}
bool Products::gelu(const __nv_bfloat16* x, const __nv_bfloat16* w, const float* bias, __nv_bfloat16* y, int rows, int cols, int k) const {
    return launch<Then::gelu>(*this, x, w, bias, y, rows, cols, k);
}
bool Products::residual(const __nv_bfloat16* x, const __nv_bfloat16* w, const float* bias, float* y, int rows, int cols, int k) const {
    return launch<Then::residual>(*this, x, w, bias, y, rows, cols, k);
}
bool Products::plain(const __nv_bfloat16* x, const __nv_bfloat16* w, const float* bias, float* y, int rows, int cols, int k) const {
    return launch<Then::plain>(*this, x, w, bias, y, rows, cols, k);
}

}  // namespace qwada::vision
