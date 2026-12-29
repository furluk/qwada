// src/models/qwen4exp/kernels/shared_gate_up.cu - the shared expert's gate and up projections at its own widths.
#include "qwada/models/qwen4exp/kernels/shared_gate_up.hpp"
#include "qwada/kernels/mmvq_rows.cuh"
#include "qwada/kernels/native_mmvq.hpp"

#include <stdexcept>
#include <string>

namespace qwada::kernels {
namespace {

constexpr int Q8_0 = 8, Q6_K = 14;   // GGML type ids

// The input width that has a fitted kernel, 0 when none has.
// Short Q8_0 windows overlap routed work better with one row per block.
constexpr int fitted_width(int type, int cols) {
    if (cols < 2 || cols > 8) return 0;
    if (type == Q8_0 && cols >= 5) return 2048;
    return type == Q6_K ? 2560 : 0;
}

template<class F, int Width, int Cols>
__global__ void __launch_bounds__(WARP * WARPS, 4) shared_gu_kernel(
    const typename F::Block* gate, const Q81Block* x, float* y_gate, const typename F::Block* up, float* y_up) {
    // A second grid row projects the other matrix when both share a stream.
    mmvq_rows<Width / F::DIV, 2, WARPS, Cols, F>(blockIdx.y ? up : gate, x, blockIdx.y ? y_up : y_gate,
                                                Width / 4, blockIdx.x * 2, threadIdx.y, threadIdx.x);
}

template<int Type, int Cols>
void launch(const void* gate, const void* up, const void* x, float* y_gate, float* y_up, cudaStream_t s) {
    using F = std::conditional_t<Type == Q6_K, Q6KTraits, SmallTraits<Q80Block, 8>>;
    constexpr int width = fitted_width(Type, Cols);
    launch_pdl(shared_gu_kernel<F, width, Cols>, dim3(width / 8, 2), dim3(WARP, WARPS), 0, s,
               static_cast<const typename F::Block*>(gate), static_cast<const Q81Block*>(x), y_gate,
               static_cast<const typename F::Block*>(up), y_up);
}

bool aligned(const void* p) { return p && reinterpret_cast<std::uintptr_t>(p) % 4 == 0; }

}  // namespace

bool shared_gate_up_fitted(int type, int n_in, int n_out, int ncols) noexcept {
    const int width = fitted_width(type, ncols);
    return native_mmvq_multi_exact() && width != 0 && n_in == width && n_out == width / 4;
}

bool shared_gate_up_pair(int type, const void* gate, const void* up, const void* x_q8_1, float* y_gate, float* y_up,
                         int n_in, int n_out, int ncols, void* stream) {
    if (!shared_gate_up_fitted(type, n_in, n_out, ncols))
        return native_mmvq_pair(type, gate, up, x_q8_1, y_gate, y_up, n_in, n_out, ncols, stream);
    if (!aligned(gate) || !aligned(up) || !aligned(x_q8_1) || !aligned(y_gate) || !aligned(y_up) || !stream)
        throw std::invalid_argument("shared gate/up requires non-null 4-byte aligned device pointers and a stream");
    const auto s = static_cast<cudaStream_t>(stream);
    switch (type == Q6_K ? ncols : 8 + ncols) {
    case 2: launch<Q6_K, 2>(gate, up, x_q8_1, y_gate, y_up, s); break;
    case 3: launch<Q6_K, 3>(gate, up, x_q8_1, y_gate, y_up, s); break;
    case 4: launch<Q6_K, 4>(gate, up, x_q8_1, y_gate, y_up, s); break;
    case 5: launch<Q6_K, 5>(gate, up, x_q8_1, y_gate, y_up, s); break;
    case 6: launch<Q6_K, 6>(gate, up, x_q8_1, y_gate, y_up, s); break;
    case 7: launch<Q6_K, 7>(gate, up, x_q8_1, y_gate, y_up, s); break;
    case 8: launch<Q6_K, 8>(gate, up, x_q8_1, y_gate, y_up, s); break;
    case 13: launch<Q8_0, 5>(gate, up, x_q8_1, y_gate, y_up, s); break;
    case 14: launch<Q8_0, 6>(gate, up, x_q8_1, y_gate, y_up, s); break;
    case 15: launch<Q8_0, 7>(gate, up, x_q8_1, y_gate, y_up, s); break;
    case 16: launch<Q8_0, 8>(gate, up, x_q8_1, y_gate, y_up, s); break;
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(std::string("shared gate/up: ") + cudaGetErrorString(error));
    return true;
}

}  // namespace qwada::kernels
