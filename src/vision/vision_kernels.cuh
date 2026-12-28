// src/vision/vision_kernels.cuh - the encoder's device kernels (launchers on a stream).
//
// The products are in products.hpp.  Activations: x is the fp32 residual stream [n][1152], a product's input bf16.  q, k, v are fp16 [16 heads][n][72].
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace qwada::vision {

/// The canvas (interleaved rgb, gx patches wide) as `patchify` cuts it: out [n][768], normalised, in merge order.
void launch_patches(const uint8_t* rgb, float* out, int n, int gx, cudaStream_t s);
/// x[t] += patch bias + bilinear position embedding (48x48 table) for the patch at merge-order row t.
void launch_embed_finish(float* x, const float* bias, const float* pos_table, int n, int gx, int gy, cudaStream_t s);
/// tab[t][j] = (cos, sin) of the rotation of pair j (0..35) for merge-order row t.
void launch_rope_table(float* tab, int n, int gx, cudaStream_t s);
/// y[t] = (x[t] - mean) / sqrt(var + eps) * w + b, as bf16; rows of 1152.
void launch_layernorm(const float* x, const float* w, const float* b, __nv_bfloat16* y, int n, float eps, cudaStream_t s);
/// Full attention within each of `pictures` runs of n tokens, 16 heads of 72 (q, k, v [16][pictures * n][72]): out
/// [pictures * n][1152] bf16 (head h at columns h * 72).
void launch_attention(const __half* q, const __half* k, const __half* v, __nv_bfloat16* out, int n, int pictures,
                      float scale_log2, cudaStream_t s);

}  // namespace qwada::vision
