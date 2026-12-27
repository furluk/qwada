// include/qwada/kernels/mxfp4_experts.hpp - gateless MXFP4 experts on the card: up rows, the squared ReLU of a soft-capped
// value, down rows.
//
// A blob is [up rows: n_ff rows of n_embd values | down rows: n_embd rows of n_ff values], a row its 17-byte blocks
// (E8M0 scale, then 32 E2M1 codes, low nibbles first). Blobs are 16-byte aligned.
#pragma once

#include <cstddef>
#include <cstdint>

namespace qwada::kernels {

struct Mxfp4ExpertLayout {
    int n_embd = 0, n_ff = 0;
    float cap = 0.0f;          // the activation is max(cap tanh(v / cap), 0)^2
    size_t up_row = 0, down_row = 0, down_off = 0, bytes = 0;
};

/// Throws std::invalid_argument on a shape without a kernel (n_embd 768, n_ff a multiple of 512 up to 4096).
Mxfp4ExpertLayout mxfp4_expert_layout(int n_embd, int n_ff, float cap);

size_t mxfp4_expert_scratch_bytes(const Mxfp4ExpertLayout& L, int64_t cap_entries);

/// Group g is the blob at device address grp_ptr[g] and its entries [grp_start[g], grp_start[g + 1]); entry e reads token
/// ent_tok[e]'s q8_1 row of x_q8_1 and writes row ent_dst[e] of `out` (n_embd floats). The counts are read on the device.
/// `group_entries`: the most entries one group can hold (a window's tokens). `grid_groups` groups run side by side, a
/// block row striding over the rest (0 = cap_groups). The results depend on neither, nor on an entry's neighbours.
void mxfp4_expert_grouped(const Mxfp4ExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                          const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                          int64_t cap_entries, int group_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                          int64_t grid_groups = 0);

}  // namespace qwada::kernels
