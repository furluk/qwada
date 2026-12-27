#pragma once

#include "common.hpp"
#include "qwada/models/qwen4exp/decode/mtp.hpp"
#include "qwada/models/qwen4exp/decode/layout.hpp"
#include "qwada/models/qwen4exp/kernels/qsa.hpp"
#include "qwada/models/qwen4exp/kernels/kv_stream.hpp"
#include "qwada/models/qwen4exp/kernels/kv_q4.hpp"
#include "qwada/models/qwen4exp/decode/native_head.hpp"
#include "qwada/models/qwen4exp/kernels/verify_kernels.hpp"
#include "qwada/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include <vector>

namespace qwada::prefill::detail {

// Either cudaMalloc (owned, freed with the object) or a bump allocation from a borrowed region; with no base and
// no region it only counts, which is how `bytes_needed` sizes the region.
struct Alloc {
    uint8_t* base = nullptr;
    uint64_t cap = 0, used = 0;
    uint8_t* spare = nullptr;
    uint64_t spare_cap = 0, spare_used = 0;
    bool count_only = false;
    std::vector<void*>* owned = nullptr;
    static uint64_t padded(uint64_t size) { return (size + 256 + 255) & ~255ull; }
    template <typename T> T* take(size_t n, bool& ok) {
        const uint64_t bytes = padded(n * sizeof(T));
        // Keep each buffer contiguous. Counting and carving make the same first-fit choices.
        if (bytes <= spare_cap - spare_used) {
            spare_used += bytes;
            return count_only ? nullptr : reinterpret_cast<T*>(spare + (spare_used - bytes));
        }
        if (count_only) { used += bytes; return nullptr; }
        if (base != nullptr) {
            if (used + bytes > cap) { ok = false; return nullptr; }
            T* p = (T*) (base + used);
            used += bytes;
            return p;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) { ok = false; return nullptr; }
        owned->push_back(p);
        used += bytes;
        return (T*) p;
    }
};

// Walk the final turn in consumption order. Split at batch boundaries, wrap and disjoint allocations.
template<class Release>
bool release_ring(size_t issued, int ring, uint8_t* const* slots, size_t pitch, const int* used_of, Release release) {
    if (issued < (size_t) ring) return true;
    for (size_t k = issued - ring; k < issued;) {
        const int sl = (int) (k % ring);
        const int event = used_of[sl];
        const uintptr_t base = (uintptr_t) slots[sl];
        int count = 1;
        while (k + count < issued && sl + count < ring && used_of[sl + count] == event &&
               (uintptr_t) slots[sl + count] == base + count * pitch) ++count;
        if (!release(event, Prefill::RingRange{base, count * pitch})) return false;
        k += count;
    }
    return true;
}

constexpr int64_t GEMM_SCRATCH = 32ll << 20;        // FP16 elements for the largest dequantized dense weight
constexpr size_t GEMM_WS = 32u << 20;               // cuBLAS workspace

// Which layers' experts go through MMQ (both weight types covered; the Q2_0 pack always - its blob
// is converted to GGUF Q2_0 blocks on the gather), whether any layer keeps the FP16 path (IQ1_M), and the largest
// gate/up and down matrices a group buffer slot holds.
constexpr int MMQ_GROUP = 16;
static_assert(STAGE >= 2 * MMQ_GROUP, "the staging ring holds two groups");

// Each source token needs one host row even if several CPU experts read it.
inline int compact_cpu_rows(const int32_t* src, int64_t rows, int64_t tokens, int32_t* index, int32_t* unique) {
    std::fill_n(index, tokens, -1);
    int count = 0;
    for (int64_t i = 0; i < rows; ++i) {
        const int32_t t = src[i];
        if (index[t] >= 0) continue;
        index[t] = count;
        unique[count++] = t;
    }
    return count;
}

// Predictions are copied in increasing slot order before any on-demand copy.
// On-demand slots wrap, but their copies follow the expert walk.
inline int last_staged_copy(const int* slots, int count) {
    int last = -1;
    for (int i = count - 1; i >= 0; --i) {
        if (slots[i] < STAGE) return slots[i];
        last = std::max(last, slots[i]);
    }
    return last;
}
// MMQ reads up to one 256-value tile past a matrix's last row when the row length is not a multiple of it (the down
// product: 640 values).  Those bytes meet zero activations, which is harmless only if they decode to finite numbers -
// llama.cpp zero-pads after every tensor, and so does a group buffer: this many zeroed bytes follow its last expert.
constexpr size_t MMQ_TAIL = 4096;
// A group buffer's down part ends in MMQ_GROUP 16-byte slots after its zeroed tail: each NVFP4 expert's FP32 scale
// tail {s_gate, s_up, s_down, 0}, gathered with it and applied in mmq::swiglu.
constexpr size_t MMQ_SCALES = (size_t) MMQ_GROUP * 16;
struct MmqPlan {
    bool any = false, fallback = true;
    bool packed_hidden = false;
    std::vector<char> layer;                   // per layer: MMQ
    size_t gu_max = 0, d_max = 0;
    bool compact_weights() const { return packed_hidden && any && !fallback; }
    size_t gu_bytes() const { return MMQ_GROUP * gu_max + MMQ_TAIL; }
    size_t down_bytes() const { return MMQ_GROUP * d_max + MMQ_TAIL + MMQ_SCALES; }
    size_t down_offset() const { return Alloc::padded(gu_bytes()); }
    bool share_gemm() const {
        return compact_weights() && down_offset() + down_bytes() <= GEMM_SCRATCH * sizeof(uint16_t);
    }
};

// A peer card slower than the main one takes the rows of routed-only chunks up to this size, no more.
constexpr int64_t kPeerSlowRows = 2559;
constexpr size_t al256(size_t v) { return (v + 255) & ~(size_t) 255; }

constexpr size_t kPleMinBatch = 64;
// A relayout can switch to scalar FP32 gathers. Every scratch region holds at least
// T * D gate floats, so only smaller chunks can fall below the batch threshold.
inline size_t ple_buffer_bytes(size_t T, size_t packed_row) {
    const size_t scalar_limit = (kPleMinBatch * ple_row_bytes() - 1) / (D * sizeof(float));
    const size_t scalar = std::min(T, scalar_limit) * N * sizeof(float);
    return std::max(scalar, T * packed_row);
}
size_t ple_buffer_bytes(size_t T, const core::SessionState& ss);

const MmqPlan& mmq_plan();
// MMQ addresses absolute rows. Keep the packed gate/up writes within this group's down rows.
inline float* group_gu(float* gu, float* dm, int64_t first) {
    return gu == dm ? dm + first * (N - 2 * FF) : gu;
}
float* grp_scales(uint8_t* grp_d);
// The pages of the K/V staging pool a streamed session's next read needs (0: it reads its own slots).
int64_t stage_pages(const core::SessionState& ss);
void take_stage(Alloc& o, const core::SessionState& ss, const qwada::kernels::QsaShapes& s,
                qwada::kernels::KvHostPools& st, bool& ok);
qwada::kernels::QsaAttnPools pools_of(const qwada::kernels::KvHostPools& h, const int32_t* table);
uint64_t gdn_qkv_bytes(size_t T);
uint64_t gdn_set_bytes(size_t T);
uint64_t hc_set_bytes(size_t T);
struct QsaRows {
    float *kc, *vc, *idx_raw, *q_idx, *scores, *qf, *q, *attn, *scratch;
    uint16_t* gated;
    int32_t* ids;
    uint64_t live, logical;
};
QsaRows qsa_rows(Alloc a, size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch,
                 const qwada::kernels::QsaShapes& s, bool compact, bool& ok);
bool fused_layout(size_t T, bool src);

struct Scratch {
    uint64_t region, mixed_offset, batch_bytes;
    bool joined;

    uint64_t bytes(size_t T) const {
        return joined ? std::max(region, mixed_offset + Alloc::padded(T * N * sizeof(float))) : region;
    }
};
Scratch scratch_plan(size_t T, int64_t n_expert, bool fused, uint64_t attention, bool packed_hidden,
                     uint64_t logical_attention = 0);

}  // namespace qwada::prefill::detail
