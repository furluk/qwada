// src/models/qwen4exp/kernels/draft_projection.cu - the drafters' Q4_K projections at their own widths.
#include "qwada/models/qwen4exp/kernels/draft_projection.hpp"
#include "qwada/kernels/mmvq_rows.cuh"
#include "qwada/kernels/native_mmvq.hpp"

#include <stdexcept>
#include <string>

namespace qwada::kernels {
namespace {

// Two weight blocks fit in one warp, with no cross-warp partial sums.
__global__ void q4_k_draft_short_kernel(const Q4KBlock* __restrict__ w, const Q81Block* __restrict__ x,
                                         uint16_t* __restrict__ y, int n_out) {
    pdl_wait();
    const int row = blockIdx.x * WARPS + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x, part = lane / Q4KTraits::T, kqs = Q4KTraits::kqs(lane);
    const auto weight = Q4KTraits::load(w + std::size_t(row) * 2 + part, kqs);
    // Preserve the single-column accumulator's addition to positive zero.
    float sum[8] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j)
        sum[j] += Q4KTraits::apply(weight, x + (2 * j + part) * Q4KTraits::KBY, kqs);
    store_warp_sums(sum, y, row, n_out, lane);
}

template<int Width, int Rows, int Warps, int Cols>
__global__ void __launch_bounds__(Warps * WARP, Rows == 4 ? 3 : 4) q4_k_draft_kernel(
    const Q4KBlock* __restrict__ w, const Q81Block* __restrict__ x, uint16_t* __restrict__ y, int n_out) {
    mmvq_rows<Width / QK, Rows, Warps, Cols>(w, x, y, n_out, blockIdx.x * Rows, threadIdx.y, threadIdx.x);
}

template<int Tiles>
__global__ void __launch_bounds__(WARPS * WARP, Tiles == 5 ? 3 : 4) q4_k_prompt_kernel(
    const Q4KBlock* __restrict__ w, const Q81Block* __restrict__ x, uint16_t* __restrict__ y, int n_out) {
    constexpr int stride = Tiles * Q4KTraits::BPI * Q4KTraits::KBY;
    const std::size_t col = blockIdx.y * 8;
    mmvq_rows<Tiles * Q4KTraits::BPI, WARPS, WARPS, 8>(
        w, x + col * stride, y + col * n_out, n_out, blockIdx.x * WARPS, threadIdx.y, threadIdx.x);
}

template<int Width, int Cols>
bool launch(const Q4KBlock* w, const Q81Block* x, uint16_t* y, int n_out, cudaStream_t s) {
    constexpr int rows = Width == 2560 || Width == 7680 || Width == 10240 ? 4 : 2;
    constexpr int warps = Width == 2560 ? 5 : WARPS;
    launch_pdl(q4_k_draft_kernel<Width, rows, warps, Cols>, dim3(unsigned(n_out / rows)), dim3(WARP, warps),
               0, s, w, x, y, n_out);
    return true;
}

/// False without a launch when no kernel is fitted to the shape.
template<int Cols>
bool launch_fitted(const Q4KBlock* w, const Q81Block* x, uint16_t* y, int n_in, int n_out, cudaStream_t s) {
    if (n_in == 2048 && n_out == 1024) return launch<2048, Cols>(w, x, y, n_out, s);
    if constexpr (Cols >= 5) {
        if (n_in == 10240 && n_out == 2048) return launch<10240, Cols>(w, x, y, n_out, s);
    }
    if constexpr (Cols == 8) {
        if (n_in == 512) {
            const unsigned blocks = (unsigned(n_out) + WARPS - 1) / WARPS;
            launch_pdl(q4_k_draft_short_kernel, dim3(blocks), dim3(WARP, WARPS), 0, s, w, x, y, n_out);
            return true;
        }
        if (n_in == 2048 && n_out == 512) return launch<2048, 8>(w, x, y, n_out, s);
        if (n_out >= 1024 && n_out % WARPS == 0) {
            switch (n_in) {
            case 2048: return launch<2048, 8>(w, x, y, n_out, s);
            case 2560: return launch<2560, 8>(w, x, y, n_out, s);
            case 4096: return launch<4096, 8>(w, x, y, n_out, s);
            case 6144: return launch<6144, 8>(w, x, y, n_out, s);
            case 7680: return launch<7680, 8>(w, x, y, n_out, s);
            }
        }
    }
    return false;
}

bool aligned(const void* p) { return p && reinterpret_cast<std::uintptr_t>(p) % 4 == 0; }

void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(std::string("draft projection: ") + cudaGetErrorString(error));
}

}  // namespace

void draft_q4_k_mmvq(const void* weights, const void* x_q8_1, uint16_t* y, int n_in, int n_out, int ncols, void* stream) {
    if (native_mmvq_multi_exact() && n_out > 0 && aligned(weights) && aligned(x_q8_1) && aligned(y) && stream) {
        const auto* w = static_cast<const Q4KBlock*>(weights);
        const auto* x = static_cast<const Q81Block*>(x_q8_1);
        const auto s = static_cast<cudaStream_t>(stream);
        bool done = false;
        switch (ncols) {
        case 2: done = launch_fitted<2>(w, x, y, n_in, n_out, s); break;
        case 3: done = launch_fitted<3>(w, x, y, n_in, n_out, s); break;
        case 4: done = launch_fitted<4>(w, x, y, n_in, n_out, s); break;
        case 5: done = launch_fitted<5>(w, x, y, n_in, n_out, s); break;
        case 6: done = launch_fitted<6>(w, x, y, n_in, n_out, s); break;
        case 7: done = launch_fitted<7>(w, x, y, n_in, n_out, s); break;
        case 8: done = launch_fitted<8>(w, x, y, n_in, n_out, s); break;
        }
        if (done) return launch_check();
    }
    native_q4_k_mmvq_bf16(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void draft_q4_k_prompt(const void* weights, const void* x_q8_1, uint16_t* y, int n_in, int n_out, int ncols, void* stream) {
    constexpr int tile = Q4KTraits::DIV * Q4KTraits::BPI;
    if ((n_in != tile && n_in != 5 * tile) || n_out <= 0 || n_out % WARPS || ncols <= 0 || ncols > 256 || ncols % 8 ||
        !aligned(weights) || !aligned(x_q8_1) || !aligned(y) || !stream)
        throw std::invalid_argument("invalid Q4_K prompt projection");
    const auto kernel = n_in == tile ? q4_k_prompt_kernel<1> : q4_k_prompt_kernel<5>;
    launch_pdl(kernel, dim3(n_out / WARPS, ncols / 8), dim3(WARP, WARPS), 0, static_cast<cudaStream_t>(stream),
               static_cast<const Q4KBlock*>(weights), static_cast<const Q81Block*>(x_q8_1), y, n_out);
    launch_check();
}

}  // namespace qwada::kernels
