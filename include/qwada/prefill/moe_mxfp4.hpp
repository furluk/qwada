// include/qwada/prefill/moe_mxfp4.hpp - gateless MXFP4 experts over a prompt chunk's rows, on int8 tensor cores.
//
// The weights are read in place from each expert's blob: up rows of 17-byte blocks (an E8M0 scale, 32 E2M1 codes), then the
// down rows by columns (qwada/kernels/cpu/mxfp4_cols.hpp). The doubled E2M1 values are integers up to 12, so a block's product
// with 32 int8 activations is exact. The activations are rounded once a token (and the hidden rows once a pair) with a scale
// per 32 values, as the decode path does.
#pragma once

#include <cstddef>
#include <cstdint>

namespace qwada::prefill::mxfp4 {

/// The experts' shape: up [n_ff][n_embd], h = max(cap tanh(v / cap), 0)^2, down [n_embd][n_ff].
struct Shape {
    int n_embd = 0, n_ff = 0;
    float cap = 0.0f;
};
/// Whether the kernels are built for it (768 x 4096).
bool supported(const Shape& s);

/// Bytes of `rows` rows of `cols` values (a multiple of 128) as the products' int8 activations.
size_t act_bytes(int64_t rows, int64_t cols);
/// x [rows][cols] FP32 -> `act` (act_bytes(rows, cols)).
void quantize_act(const float* x, int64_t rows, int64_t cols, void* act, void* stream);

/// Bytes of the grouping's tables for `pairs` (row, slot) pairs over `n_expert` experts (at most 1024).
size_t group_bytes(int64_t pairs, int n_expert);
/// The pairs of the choices ids [pairs = rows k] listed by expert: entry i of the list is pair `pair[i]` of token `tok[i]`.
/// The order inside an expert is not fixed; no result depends on it. `scratch` starts with each expert's number of pairs
/// (int32 [n_expert]).
void group(const int32_t* ids, int64_t pairs, int k, int n_expert, void* scratch, int32_t* pair, int32_t* tok, void* stream);

/// The experts of one layer over the pairs `group` listed: blobs [2][n_expert] (device table of the device addresses of their up
/// rows and of their down rows, 16-byte aligned, read only for an expert with pairs; 0 as its down rows' leaves its pairs out and
/// their rows of `out` as they are), `lat` the tokens'
/// activations (quantize_act of [tokens][n_embd]), `hidden` scratch of act_bytes(pairs, n_ff), pair p's result into
/// out + p n_embd.
void experts(const Shape& s, const unsigned long long* blobs, int n_expert, int64_t pairs, const void* scratch,
             const int32_t* pair, const int32_t* tok, const void* lat, void* hidden, float* out, void* stream);

}  // namespace qwada::prefill::mxfp4
