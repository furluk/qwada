#pragma once

#include "qwada/models/qwen4exp/prefill/prefill.hpp"
#include "hybrid.hpp"
#include "qwada/kernels/cpu/expert_layout.hpp"
#include "qwada/models/qwen4exp/decode/layout.hpp"
#include "qwada/models/qwen4exp/geometry.hpp"
#include "qwada/models/qwen4exp/shape.hpp"
#include "qwada/models/qwen4exp/prefill/gemm.hpp"
#include "qwada/models/qwen4exp/kernels/ngram.hpp"
#include <algorithm>
#include <chrono>
#include <string>
#include <utility>
#include <vector>

namespace qwada::prefill::detail {

using Clock = std::chrono::steady_clock;
constexpr float EPS = 1e-6f;
// The active shape's widths (models/qwen4exp/shape.hpp) and the pack's expert counts, which the prompt path reads at run time:
// `sync_dims` copies them in at each entry (init, bytes_needed, layout_fits), before anything here is read.
struct Dims {
    int64_t N, D, C, ZV, HV, FF, NH, LR, K, NE;
    constexpr explicit Dims(const qwada::models::qwen4exp::Shape& s)
        : N(s.embd), D(4 * s.embd), C(s.conv()), ZV(s.value()), HV(s.gdn_v), FF(s.ff), NH(s.heads), LR(s.lr), K(s.top_k),
          NE(s.n_expert) {}
};
inline Dims g_dims{qwada::models::qwen4exp::kFlash};
inline void sync_dims(const core::ModelGeometry& g) {
    g_dims = Dims(qwada::models::qwen4exp::active_shape());
    g_dims.K = g.n_expert_used;
    g_dims.NE = g.n_expert;
}
inline const int64_t &N = g_dims.N, &D = g_dims.D, &C = g_dims.C, &ZV = g_dims.ZV, &HV = g_dims.HV, &FF = g_dims.FF,
                     &NH = g_dims.NH, &LR = g_dims.LR, &K = g_dims.K, &NE = g_dims.NE;
constexpr int64_t HC = 4;
inline uint64_t ple_row_bytes() {
    return (uint64_t) (3 * qwada::kernels::ple_hc_dim() + N + 4) * 4 + (uint64_t) N * 2 + 4096;
}
// staging holds the largest blob of the pack (a native pack's blobs differ per layer)
inline int64_t MAXBLOB() { return (int64_t) qwada::kernels::cpu::expert_layout().max_blob; }
// host->device expert staging ring of a chunk below stream_all_min(): two groups of MMQ_GROUP experts, so a slot is
// copied into again only once the group that read it has run
constexpr int STAGE = 32;
// One set of slots after STAGE holds the next layer's predicted experts.
inline int ahead_slots(size_t T) {
    if (qwada::models::qwen4exp::shape_is_flash() && T >= 4096) return 96;
    return (int) std::min<size_t>(64, T / 32);
}
// From the chunk size stream_all_min() on, every non-resident expert of every layer streams in a fixed order through a
// ring_slots()-slot ring (nearly every expert is routed at such a chunk), so the copy engine keeps working through the
// attention halves instead of waiting for each layer's routing.
constexpr int RING_MAX = 384;           // the arrays; the ring itself is ring_slots()
// The default threshold for streaming every expert also sizes scratch and staging. Staging every
// non-resident expert costs the same whatever the chunk, so it pays only once most of them are routed anyway.
extern int64_t g_stream_all_min;
inline int64_t stream_all_min() { return HybridChunk::threshold(g_stream_all_min); }
// The streamed ring's slots (one whole expert blob each, the same for every pack).  g_ring_depth caps the depth the
// next layout is laid out with.
constexpr int kPrefillRing = 256;
// From kDeepRingTokens tokens on, a layer's attention half outlasts the copies a kPrefillRing-slot ring holds: the copy
// engine stops until the layer's experts start, and their walk then waits for the layer's last copies.  Such a chunk
// streams through a deeper ring (its slots come out of the same loan); the fused kernels' batches, a third of the ring
// each, grow with it.
constexpr int kPrefillRingDeep = 384;
constexpr int64_t kDeepRingTokens = 16384;
// Stream through attention, then use the fused row counts to skip empty experts.
// Shorter chunks reach the router sooner. Long chunks hide the copies already.
inline size_t expert_stream_prefix(int64_t rows, int ring) {
    if (!qwada::models::qwen4exp::shape_is_flash() || rows < 6144 || rows > 12288 || ring < kPrefillRing)
        return SIZE_MAX;
    return rows <= 6400 ? 160 : rows <= 7680 ? 192 : 224;
}
extern int g_ring_depth;
bool fused_ring();
inline int ring_slots(size_t T) {
    if ((int64_t) T < stream_all_min()) {
        // Short Qwen4 chunks can also stream fused batches through this ring.
        const bool fused = !qwada::models::qwen4exp::shape_is_flash() && T >= 2048;
        return std::min(g_ring_depth, fused ? 160 : STAGE + ahead_slots(T));
    }
    const bool deep = (int64_t) T >= kDeepRingTokens;
    return std::min(g_ring_depth, deep ? kPrefillRingDeep : kPrefillRing);
}
inline int prediction_slots(int64_t capacity, int ring) {
    // A short tail in a streamed layout can use half the extra slots for predictions.
    if (capacity >= stream_all_min()) return (ring - STAGE) / 2;
    return std::min(ring - STAGE, ahead_slots((size_t) capacity));
}
// The experts the cache holds now by the live residency table (it follows the adaptive swaps), with the lent ones, which
// that table marks not resident while a read has their slots.
inline void cached_experts(const int32_t* residency, size_t n, const std::vector<std::pair<int32_t, int32_t>>* lent,
                           std::vector<uint8_t>& out) {
    out.assign(n, 0);
    for (size_t i = 0; residency != nullptr && i < n; ++i) out[i] = residency[i] >= 0;
    if (lent != nullptr)
        for (const auto& [i, slot] : *lent) out[(size_t) i] = 1;
}
constexpr int DQ = 2;              // dequantized-expert ring (FP16 gate/up + down)
inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// Returns true when mixed already holds the native expert input.
bool up_mix(Gemm& gm, const uint16_t* w_up, const uint16_t* lo16, float* gated, const float* R, const float* rs,
            const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream, bool pack = false);
const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err);
bool native_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                 std::string& err, int64_t ldy = 0);
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ld = 0);
extern double g_pinned_share;
}  // namespace qwada::prefill::detail
