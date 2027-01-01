// src/models/mistral5/kernels/launch.cuh - a kernel launch with its error reported as an exception, and the q8_1 codes and BF16
// halves a glue kernel leaves (adapted from Basalt).
#pragma once

#include "qwada/kernels/q8_1_finite.hpp"
#include "qwada/models/mistral5/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace qwada::models::mistral5 {

inline void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

template <class K, class... A>
void launch(K kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, A... args) {
    kernel<<<grid, block, smem, stream>>>(args...);
}

struct Q81 {   // a q8_1 block, as native_quantize_q8_1 writes it
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "q8_1 block");

/// Value i of a q8_1 row set from the warp's lanes, lane l holding value i - i % 32 + l (every lane calls it).
__device__ __forceinline__ void q8_1_put(float xi, Q81* y, int64_t i) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = qwada::kernels::q8_1_finite(amax / 127.0f);
    y[i / 32].qs[i % 32] = qwada::kernels::q8_1_quant(xi, d, amax);
    if (i % 32 == 0) y[i / 32].ds = qwada::kernels::q8_1_ds(d, sum);
}

__device__ __forceinline__ void put_halves(float v, const Halves& to, size_t i) {
    const __nv_bfloat16 hi = __float2bfloat16_rn(v);
    to.hi[i] = __bfloat16_as_ushort(hi);
    if (to.lo) to.lo[i] = __bfloat16_as_ushort(__float2bfloat16_rn(v - __bfloat162float(hi)));
}

}  // namespace qwada::models::mistral5
