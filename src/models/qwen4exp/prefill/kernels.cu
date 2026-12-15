// src/models/qwen4exp/prefill/kernels.cu - see include/qwada/models/qwen4exp/prefill/kernels.hpp.
#include "qwada/models/qwen4exp/prefill/kernels.hpp"
#include "qwada/models/qwen4exp/kernels/mrope.hpp"
#include "qwada/models/qwen4exp/kernels/router_top10.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "qwada/log.hpp"

#include "qwada/models/qwen4exp/shape.hpp"

namespace qwada::prefill {
using models::qwen4exp::kA3b;
using models::qwen4exp::kA3bShape;
using models::qwen4exp::kFlash;
using models::qwen4exp::kShapeCount;
using models::qwen4exp::shape_index;
static_assert(kShapeCount == 2, "each shape has its own copy of this file's code below and a case in each entry point");

// the code once for each shape: Flash-Next's copy is the code it always had
#define Q4_NS q4_flash
#define Q4_SHAPE kFlash
#include "kernels_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_a3b
#define Q4_SHAPE kA3b
#include "kernels_body.inc"
#undef Q4_NS
#undef Q4_SHAPE

// the entry points, to the active shape's copy
void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size, uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, void* stream, const qwada::kernels::KvHostPools* host, const qwada::kernels::KvHostPools* stage) {
    if (shape_index() == kA3bShape) return q4_a3b::kv_append(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage);
    return q4_flash::kv_append(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage);
}
void to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::to_f16(x, y, n, stream);
    return q4_flash::to_f16(x, y, n, stream);
}
void round_f16(const float* x, float* y, int64_t n, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::round_f16(x, y, n, stream);
    return q4_flash::round_f16(x, y, n, stream);
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo) {
    if (shape_index() == kA3bShape) return q4_a3b::to_bf16(x, y, n, stream, ylo);
    return q4_flash::to_bf16(x, y, n, stream, ylo);
}
void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo) {
    if (shape_index() == kA3bShape) return q4_a3b::gr_norm(R, w_norm, eps, xn, xn16, T, stream, xn16_lo);
    return q4_flash::gr_norm(R, w_norm, eps, xn, xn16, T, stream, xn16_lo);
}
void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo) {
    if (shape_index() == kA3bShape) return q4_a3b::gr_norm_rs(R, w_norm, eps, rs, xn16, T, stream, xn16_lo);
    return q4_flash::gr_norm_rs(R, w_norm, eps, rs, xn16, T, stream, xn16_lo);
}
void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    if (shape_index() == kA3bShape) return q4_a3b::gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
    return q4_flash::gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
}
bool gr_up_mix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo, bool pack) {
    if (shape_index() == kA3bShape) return q4_a3b::gr_up_mix(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo, pack);
    return q4_flash::gr_up_mix(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo, pack);
}
void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo) {
    if (shape_index() == kA3bShape) return q4_a3b::gr_write_norm_rs(R, bo, inj, inj_ld, w_norm_next, eps, rs, xn16, T, stream, xn16_lo);
    return q4_flash::gr_write_norm_rs(R, bo, inj, inj_ld, w_norm_next, eps, rs, xn16, T, stream, xn16_lo);
}
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo) {
    if (shape_index() == kA3bShape) return q4_a3b::gr_silu(lo, lo16, T, stream, lo16_lo);
    return q4_flash::gr_silu(lo, lo16, T, stream, lo16_lo);
}
void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    if (shape_index() == kA3bShape) return q4_a3b::gr_mix(xn, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
    return q4_flash::gr_mix(xn, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
}
void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::gr_write(R, bo, inj, inj_ld, T, stream);
    return q4_flash::gr_write(R, bo, inj, inj_ld, T, stream);
}
void gr_broadcast(const float* e, float* R, int64_t T, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::gr_broadcast(e, R, T, stream);
    return q4_flash::gr_broadcast(e, R, T, stream);
}
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::gdn_gates(ab, dt, ssm_a, gate, beta, T, stream);
    return q4_flash::gdn_gates(ab, dt, ssm_a, gate, beta, T, stream);
}
void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::gdn_conv(history, qkv, conv_w, h, T, stream);
    return q4_flash::gdn_conv(history, qkv, conv_w, h, T, stream);
}
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, int64_t k, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::route(logits, ids, weights, T, n_expert, k, stream);
    return q4_flash::route(logits, ids, weights, T, n_expert, k, stream);
}
void route_count(const int32_t* ids, int64_t n, uint32_t* hist, int n_expert, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::route_count(ids, n, hist, n_expert, stream);
    return q4_flash::route_count(ids, n, hist, n_expert, stream);
}
void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::blob_dequant(blob, gu16, down16, stream);
    return q4_flash::blob_dequant(blob, gu16, down16, stream);
}
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::blob_dequant_f16(blob, gu16, down16, stream);
    return q4_flash::blob_dequant_f16(blob, gu16, down16, stream);
}
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::swiglu_interleaved(gu, h16, n, stream);
    return q4_flash::swiglu_interleaved(gu, h16, n, stream);
}
void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::swiglu_pair(g, u, h16, n, stream);
    return q4_flash::swiglu_pair(g, u, h16, n, stream);
}
void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::copy_f32_wide(dst, src, n, stream);
    return q4_flash::copy_f32_wide(dst, src, n, stream);
}
void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::copy_i32(dst, src, n, stream);
    return q4_flash::copy_i32(dst, src, n, stream);
}
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::gather_rows16(x16, src, dst16, n, width, stream);
    return q4_flash::gather_rows16(x16, src, dst16, n, width, stream);
}
void moe_combine(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo, int64_t T, int64_t k, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::moe_combine(Dm, slot, w, shared, sg, bo, T, k, stream);
    return q4_flash::moe_combine(Dm, slot, w, shared, sg, bo, T, k, stream);
}
void moe_combine_norm(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg,
                      float* R, const float* inj, const float* norm, float eps, float* rs, uint16_t* xn16, int64_t T,
                      void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::moe_combine_norm(Dm, slot, w, shared, sg, R, inj, norm, eps, rs, xn16, T, stream);
    return q4_flash::moe_combine_norm(Dm, slot, w, shared, sg, R, inj, norm, eps, rs, xn16, T, stream);
}
void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::rms_rows(x, w, rows, cols, ld, eps, stream);
    return q4_flash::rms_rows(x, w, rows, cols, ld, eps, stream);
}
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0, const qwada::kernels::RopeScaling& scaling, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::rope(x, T, heads, dim, ld, pos0, scaling, stream);
    return q4_flash::rope(x, T, heads, dim, ld, pos0, scaling, stream);
}
void split_q(const float* q_full, float* q, int64_t T, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::split_q(q_full, q, T, stream);
    return q4_flash::split_q(q_full, q, T, stream);
}
void q_norm_rope(const float* q_full, const float* w_norm, float eps, float* q, int64_t T, int64_t pos0, const qwada::kernels::RopeScaling& scaling, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::q_norm_rope(q_full, w_norm, eps, q, T, pos0, scaling, stream);
    return q4_flash::q_norm_rope(q_full, w_norm, eps, q, T, pos0, scaling, stream);
}
void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::gate_attn(attn, q_full, out16, T, stream);
    return q4_flash::gate_attn(attn, q_full, out16, T, stream);
}

}  // namespace qwada::prefill
