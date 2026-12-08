// src/models/qwen4exp/kernels/dec_gdn_rec.cu - see include/qwada/models/qwen4exp/kernels/dec_gdn.hpp: the recurrence stage.
//
// Built with the flags of verify_kernels.cu, whose kernels it fuses: gdn_conv_l2_multi (conv1d + SiLU + q/k L2
// norm), gdn_ab_multi (alpha/beta gates), gdn_step_norm_multi (the recurrence and the gated RMS norm).  The q8_1 of
// the output is native_quantize_q8_1's (a fast-math file), its two divisions written as the instruction it uses.
//
// Four column groups share a block for a complete head, or each group takes its own block and the head's last block
// to finish applies the norm. Split recurrence uses one block per group; the following norm launch combines the
// groups in the same order.
#include "qwada/models/qwen4exp/kernels/dec_gdn.hpp"
#include "qwada/kernels/pdl.hpp"
#include "qwada/models/qwen4exp/kernels/verify_kernels.hpp"
#include "qwada/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include "qwada/log.hpp"

#include "qwada/models/qwen4exp/shape.hpp"

namespace qwada::kernels {
using models::qwen4exp::kA3b;
using models::qwen4exp::kA3bShape;
using models::qwen4exp::kFlash;
using models::qwen4exp::kShapeCount;
using models::qwen4exp::shape_index;
static_assert(kShapeCount == 2, "each shape has its own copy of this file's code below and a case in each entry point");

// the code once for each shape: Flash-Next's copy is the code it always had
#define Q4_NS q4_flash
#define Q4_SHAPE kFlash
#include "dec_gdn_rec_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#ifdef FZ_DEV_ONLY
// the peer mixer (dec_moe_prelude.cuh) reads Flash-Next's device code by its plain names
using namespace q4_flash;
#else
#define Q4_NS q4_a3b
#define Q4_SHAPE kA3b
#include "dec_gdn_rec_body.inc"
#undef Q4_NS
#undef Q4_SHAPE

// the entry points, to the active shape's copy
void dec_gdn_rec(const DecRecArgs& a, int n_tok, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::dec_gdn_rec(a, n_tok, stream);
    return q4_flash::dec_gdn_rec(a, n_tok, stream);
}
void dec_gdn_rec_seg(const DecRecArgs& a, const SegRow* rows, size_t state_off, int n_rows, int max_n, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::dec_gdn_rec_seg(a, rows, state_off, n_rows, max_n, stream);
    return q4_flash::dec_gdn_rec_seg(a, rows, state_off, n_rows, max_n, stream);
}
void dec_gdn_rec_split(const DecRecArgs& a, int n_tok, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::dec_gdn_rec_split(a, n_tok, stream);
    return q4_flash::dec_gdn_rec_split(a, n_tok, stream);
}
void dec_gdn_rec_norm(const DecRecArgs& a, int n_tok, void* stream) {
    if (shape_index() == kA3bShape) return q4_a3b::dec_gdn_rec_norm(a, n_tok, stream);
    return q4_flash::dec_gdn_rec_norm(a, n_tok, stream);
}

#endif
}  // namespace qwada::kernels
