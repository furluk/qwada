// src/vision/products.hpp - the encoder's products with what follows each one: D = X . W^T + bias in FP32, then the step.
//
// X is bf16 [rows][k], W bf16 [cols][k].  products_cutlass.cu computes each in one launch, so a row's result does not depend
// on the rows beside it; products_cublas.cu, for builds without CUTLASS, takes a library product and a launch for the rest.
#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace qwada::vision {

/// The q, k, v product's column at place p: the two halves of a rotary pair (j and j + 36 of a head) share a tile of eight.
__host__ __device__ constexpr int qkv_column(int p) {
    return p / 72 * 72 + p % 72 / 8 * 4 + (p & 3) + (p & 4) * 9;
}

struct Products {
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    float* scratch = nullptr;   ///< scratch_bytes(rows)

    static size_t scratch_bytes(size_t rows);

    /// W and bias in qkv_column order; rotary on q and k; fp16 head-major q, k, v ([16][n][72] each) at tokens [first, first + rows).
    bool qkv(const __nv_bfloat16* x, const __nv_bfloat16* w, const float* bias, const float* rope, __half* q, __half* k,
             __half* v, int n, int first, int rows) const;
    /// y = bf16(gelu(D))
    bool gelu(const __nv_bfloat16* x, const __nv_bfloat16* w, const float* bias, __nv_bfloat16* y, int rows, int cols, int k) const;
    /// y += D
    bool residual(const __nv_bfloat16* x, const __nv_bfloat16* w, const float* bias, float* y, int rows, int cols, int k) const;
    /// y = D
    bool plain(const __nv_bfloat16* x, const __nv_bfloat16* w, const float* bias, float* y, int rows, int cols, int k) const;
};

}  // namespace qwada::vision
