#pragma once

#include "qwada/models/qwen4exp/decode/dflash2.hpp"

#include <cuda_runtime_api.h>

namespace qwada::core::dflash2 {

constexpr int H = DFlash2::hidden;
constexpr int B = DFlash2::block;
constexpr int W = DFlash2::window;
constexpr int heads = 16;
constexpr int kv_heads = 2;
constexpr int dim = H / heads;
constexpr int kv = kv_heads * dim;
constexpr int ff = 6144;
constexpr int conv_groups = H / 16;
constexpr int conv_coeffs = 4 * conv_groups;
constexpr int rank = 256;
constexpr int top_k = 16;
constexpr int tile_keys = 128;
constexpr int tiles = (W - 1 + B + tile_keys - 1) / tile_keys;
constexpr int mask = 248077;
constexpr int vocab = 248320;
constexpr int taps = (int) DFlash2::capture_layers.size();

void project(const uint16_t* weight, const uint16_t* x, uint16_t* y, int rows, int out, int in,
             cudaStream_t stream);
void capture(const float* rows, uint16_t* taps_out, int count, int slot, cudaStream_t stream);
void widen(const uint16_t* src, float* dst, int count, cudaStream_t stream);
void norm(const uint16_t* src, const uint16_t* weight, uint16_t* dst, int rows, cudaStream_t stream);
void conv(const uint16_t* src, const uint16_t* delta, const uint16_t* base, uint16_t* dst,
          bool post, uint16_t* residual, cudaStream_t stream);
void swiglu(const uint16_t* gate_up, uint16_t* dst, cudaStream_t stream);
void qkv(const uint16_t* src, const uint16_t* q_norm, const uint16_t* k_norm, uint16_t* q, uint16_t* k,
         uint16_t* v, int rows, int64_t pos, cudaStream_t stream);
void attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* context_k,
               const uint16_t* context_v, int64_t pos, float* partial, uint16_t* out, cudaStream_t stream);
void select(const float* logits, const int* ids, const uint16_t* selector, const uint16_t* predecessor,
            const uint16_t* successor, int anchor, int count, int* out, cudaStream_t stream);

// Device-side positions and a fixed tile count let a whole draft window be captured in one CUDA graph.
void qkv_dev(const uint16_t* src, const uint16_t* q_norm, const uint16_t* k_norm, uint16_t* q, uint16_t* k,
             uint16_t* v, int rows, const int64_t* pos, cudaStream_t stream);
void attention_dev(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* context_k,
                   const uint16_t* context_v, const int64_t* pos, float* partial, uint16_t* out, cudaStream_t stream);
void select_dev(const float* logits, const int* ids, const uint16_t* selector, const uint16_t* predecessor,
                const uint16_t* successor, const int32_t* anchor, int count, int* out, cudaStream_t stream);

}  // namespace qwada::core::dflash2
