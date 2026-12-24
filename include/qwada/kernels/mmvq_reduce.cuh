#pragma once

#include "qwada/kernels/bf16_bits.hpp"
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace qwada::kernels {

template<class T>
__device__ __forceinline__ T mmvq_result(float value) {
    if constexpr (std::is_same_v<T, uint16_t>) return bf16_from_f32(value);
    else return value;
}

// Each XOR step leaves two copies of a partial sum. Keep a different
// token in each half so the remaining steps reduce all tokens together.
template<int NCOLS, class T>
__device__ __forceinline__ void store_warp_sums(float (&sum)[NCOLS], T* y, int row, int rows, int lane) {
    static_assert(NCOLS >= 1 && NCOLS <= 8);
    constexpr int groups = NCOLS > 4 ? 8 : NCOLS > 2 ? 4 : NCOLS > 1 ? 2 : 1;
    constexpr int lanes = 32 / groups;
#pragma unroll
    for (int step = groups / 2; step > 0; step /= 2) {
        const int mask = step * lanes;
#pragma unroll
        for (int j = 0; j < step; ++j) {
            const float a = sum[j], b = j + step < NCOLS ? sum[j + step] : a;
            const float peer = __shfl_xor_sync(0xffffffff, lane & mask ? a : b, mask);
            sum[j] = (lane & mask ? b : a) + peer;
        }
    }
    float value = sum[0];
#pragma unroll
    for (int mask = lanes / 2; mask > 0; mask /= 2)
        value += __shfl_xor_sync(0xffffffff, value, mask);
    const int token = lane / lanes;
    if (lane % lanes == 0 && token < NCOLS) y[std::size_t(token) * rows + row] = mmvq_result<T>(value);
}

}  // namespace qwada::kernels
