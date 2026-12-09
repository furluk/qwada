#pragma once

#include "../../../../src/models/qwen4exp/decode/dflash2_kernels.hpp"

namespace qwada::core::dflash2 {

constexpr int tile_keys = 128;
constexpr int tiles = (W - 1 + B + tile_keys - 1) / tile_keys;

void swiglu(const uint16_t* gate_up, uint16_t* dst, int rows, cudaStream_t stream, int width = ff);
void attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* context_k,
               const uint16_t* context_v, int64_t pos, float* partial, uint16_t* out, cudaStream_t stream);
void attention_dev(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* context_k,
                   const uint16_t* context_v, int rows, const int64_t* pos, float* partial, uint16_t* out,
                   cudaStream_t stream);
void dmtp_attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* context_k,
                    const uint16_t* context_v, const int64_t* pos, int capacity, bool full, float* partial,
                    uint16_t* out, cudaStream_t stream);
// project's previous kernel: one warp per output channel
void project_warp(const uint16_t* weight, const uint16_t* x, uint16_t* y, int rows, int out, int in,
                  cudaStream_t stream);
void dmtp_add_condition(uint16_t* embedding, const uint16_t* delta, cudaStream_t stream);
void dmtp_widen_clip(const uint16_t* src, float* dst, int count, float limit, cudaStream_t stream);

}  // namespace qwada::core::dflash2
