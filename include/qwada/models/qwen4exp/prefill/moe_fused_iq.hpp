// include/qwada/models/qwen4exp/prefill/moe_fused_iq.hpp - the fused int8 prompt experts (moe_fused.hpp) for the native GGUF
// experts (an expert is its raw GGUF slices [gate rows | up rows | down rows], formats per layer in
// expert_layout().fmt), used wherever available (devices with int8 MMA; others use MMQ).
//
// The grouping on the GPU (fused::group), the per-expert pointers (fused::Batch: a cache slot or a ring slot, no
// gather) and the launch shape are the Q2_0 path's.  What differs is the load stage: the i-quant blocks are decoded to
// int8 in shared memory before the mma (codebook and sign lookups, as llama.cpp's MMQ load_tiles does), with the
// block's scale per 32 (or per 16: IQ2_XS, IQ2_S, multiplied at m16n8k16) beside them.  The activations and H are
// int8 per 32 values in their natural order here (quantize_act_native), not the Q2_0 path's permuted one.
//
// Covered at Flash-Next's widths: gate/up IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS; down Q2_0, IQ4_NL, Q5_0 -
// every layer of the IQ2_XS, IQ3_XXS, IQ3_S and UD-IQ4_XS packs but the IQ1_M ones (which MMQ does not cover either).
// At Qwen4-35B-A3B's: gate/up IQ4_XS with a Q4_K down, every layer of its UD-IQ4_XS pack, on the v2 kernels.  Other
// layers keep MMQ.
#pragma once

#include "qwada/models/qwen4exp/prefill/moe_fused.hpp"

#include <cstddef>
#include <cstdint>

namespace qwada::prefill::fused {

/// One layer's native expert geometry (cpu::NativeFmt's fields the kernels read; n_embd and n_ff are the shape's).
struct NativeGeom {
    int gu_type = -1, d_type = -1;    ///< ggml types
    size_t gu_row = 0, d_row = 0;     ///< bytes per gate row and per down row
    size_t up_off = 0, down_off = 0;  ///< inside the blob
    int up_type = -1;                 ///< the up rows' type and row bytes (-1: the gate's)
    size_t up_row = 0;
};

/// requested() (int8 MMA, a shape the kernels are built for), and the kernels cover this gate/up and down pair at the
/// active shape on this device (`up_type`: the up rows' type, -1 for gu_type's; a mix is covered for the pairs the
/// kernels are built for).
bool native_supported(int gu_type, int d_type, int up_type = -1);

/// x [rows][cols] FP32 -> `xa` (act_bytes(rows, cols)): int8 per 32 values in natural order, the native kernels' form.
void quantize_act_native(const float* x, int64_t rows, int64_t cols, void* xa, void* stream);

/// experts() for native blobs: b.blob[e - e0] is the native blob of expert e (gate at 0, up at g.up_off, down at
/// g.down_off; 2-byte aligned, and every row 16-byte aligned at Qwen4-35B-A3B's widths).  `xa` from
/// quantize_act_native; H in `ha` (act_bytes(n, n_ff)); down into `dm` at the rows of `group`
/// (8-byte aligned for Q4_K).
void experts_native(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream);

/// experts_native() uses v2 for IQ3_XXS gate/up and IQ4_NL or Q5_0 down. With either down format,
/// IQ4_XS gate/up uses v2 for 16-byte aligned rows. It applies the weight scale to the dot first.
/// v2 copies raw weights with cp.async and decodes into MMA fragments. Qwen4-35B-A3B's layers run on v2
/// only.  Tests: native_v2_override(1 / 0) forces v2 on / off at Flash-Next's widths, -1 returns to the variable.
void native_v2_override(int mode);
/// v2 is wanted (the variable or the override) and its kernels run on the current device.
bool native_v2_ready();

}  // namespace qwada::prefill::fused
