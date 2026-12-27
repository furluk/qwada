#pragma once
// src/kernels/cuda/mx_mma.cuh - exact operand conversions and k16 tensor-core products for MXFP8 weights against int8
// activations: E4M3 codes and int8 values as f16 pairs, so a k16 MMA from zero is the block's exact dot product up to its
// fp32 accumulation. Adapted from Basalt.

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace qwada::kernels::mxmma {

/// MXFP8's UE8M0 block scale: 2^(u - 127), 0xFF (NaN) as 0, 0 as 2^-127.
__device__ __forceinline__ float ue8m0_f32(uint32_t u) {
    uint32_t bits = u << 23;
    bits = u == 0u ? 0x00400000u : bits;
    bits = u == 0xFFu ? 0u : bits;
    return __uint_as_float(bits);
}

/// Four int8 packed in `w` as two exact f16 pairs (`lo`: bytes 0, 1; `hi`: bytes 2, 3), exactly: each byte biased into the low
/// mantissa bits of 1024.0, then the bias subtracted.
__device__ __forceinline__ void s8x4_half2(uint32_t w, uint32_t& lo, uint32_t& hi) {
    const uint32_t shifted = w ^ 0x80808080u;
    const uint32_t p0 = __byte_perm(shifted, 0x6464u, 0x5140u);
    const uint32_t p1 = __byte_perm(shifted, 0x6464u, 0x5342u);
    const __half2 bias = __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
    const __half2 h0 = __hsub2(*reinterpret_cast<const __half2*>(&p0), bias);
    const __half2 h1 = __hsub2(*reinterpret_cast<const __half2*>(&p1), bias);
    lo = *reinterpret_cast<const uint32_t*>(&h0);
    hi = *reinterpret_cast<const uint32_t*>(&h1);
}

/// Two E4M3 codes (the low 16 bits) as an f16 pair, exactly.
__device__ __forceinline__ uint32_t e4m3x2_half2(uint32_t w) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w & 0xFFFFu), __NV_E4M3);
    return *reinterpret_cast<const uint32_t*>(&h);
}

/// d = a b + c on mma.m16n8k16 with f16 operands and fp32 accumulation.
__device__ __forceinline__ void mma_f16_k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const float (&c)[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

}  // namespace qwada::kernels::mxmma
