// src/models/mistral5/kernels/vision_products_cutlass.cu - the image encoder's part of fused_products.hpp.
#include "fused_products.hpp"

#include "launch.cuh"
#include "product_tile.cuh"
#include "vision_steps.cuh"

#include <cmath>

namespace qwada::models::mistral5 {
namespace {

// A column tile is a head of q, k or v, and a lane's columns are the rotation's pairs.
static_assert(N == kVisionHead);
__global__ void __launch_bounds__(kThreads, 2) qkv_product_kernel(const uint16_t* x, const uint16_t* w, int rows, int gx, int heads,
                                                                  float log2_theta, uint16_t* q, uint16_t* k, uint16_t* v) {
    extern __shared__ __align__(16) char buf[];
    using T = TwoSums;
    const At at = tile_at();
    const int W = heads * N, part = at.col / heads, head = at.col % heads;
    uint16_t* const out = part == 0 ? q : part == 1 ? k : v;
    T::Sums acc;
    product<T>(buf, at, x, w, rows, 3 * W, W, acc);
    pairs<T>(acc, [&](int r, int c, float a, float b) {
        r += at.row * T::M;
        if (r >= rows) return;
        if (part < 2) v_turn(r, gx, c / 2, N, log2_theta, a, b);
        *reinterpret_cast<__half2*>(out + (size_t) r * W + head * N + c) = __floats2half2_rn(a, b);
    });
}

// A lane's tiles of eight columns are the gates' and the values' in turn.
__global__ void __launch_bounds__(kThreads, 2) swiglu_product_kernel(const uint16_t* x, const uint16_t* w, int rows, int f, int n,
                                                                     uint16_t* out) {
    extern __shared__ __align__(16) char buf[];
    using T = TwoSums;
    static_assert(kGateRun == 8);
    const At at = tile_at();
    T::Sums acc;
    product<T>(buf, at, x, w, rows, 2 * f, n, acc);
    constexpr int kUp = T::WM / 16 * 4;   // from a gate's place in the sums to its value's
    int i = 0;
    pairs<T>(acc, [&](int r, int c, float g0, float g1) {
        const int own = i;
        i += 2;
        if (c & kGateRun) return;
        r += at.row * T::M, c += at.col * N;
        if (r < rows)
            *reinterpret_cast<__nv_bfloat162*>(out + (size_t) r * f + c / (2 * kGateRun) * kGateRun + c % kGateRun) =
                __floats2bfloat162_rn(v_gated(g0, acc[own + kUp]), v_gated(g1, acc[own + kUp + 1]));
    });
}

template <class K, class... A>
void run(K kernel, int cols, int rows, void* stream, A... a) {
    launch(kernel, dim3((unsigned) (cols / N), tiles_of(rows, TwoSums::M)), dim3(kThreads), TwoSums::kShared, (cudaStream_t) stream, a...);
}
}  // namespace

bool v_qkv_product(const uint16_t* w, const uint16_t* x, int rows, int gx, int heads, float theta, uint16_t* q, uint16_t* k, uint16_t* v,
                   void* stream) {
    if (heads * N % (2 * TK)) return false;
    run(qkv_product_kernel, 3 * heads * N, rows, stream, x, w, rows, gx, heads, std::log2(theta), q, k, v);
    check("v_qkv_product");
    return true;
}

bool v_swiglu_product(const uint16_t* w, int f, int n, const uint16_t* x, int rows, uint16_t* out, void* stream) {
    if (2 * f % N || n % (2 * TK)) return false;
    run(swiglu_product_kernel, 2 * f, rows, stream, x, w, rows, f, n, out);
    check("v_swiglu_product");
    return true;
}

}  // namespace qwada::models::mistral5
