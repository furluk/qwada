// basalt/models/qwen4exp/shape.hpp - the shapes of the Qwen4-Exp architecture the kernels are compiled for.
//
// A pack states its own widths in its metadata.  Each set of widths below is built into the engine; the load picks one from
// the pack's geometry (`select_shape`) and a pack of any other shape is refused.  Kernels that hold a width as a
// compile-time constant are instantiated for each shape and called through the active one, so Flash-Next keeps exactly
// the code it had.  Host code reads the active shape.
#pragma once

#include <cstdint>

namespace basalt::models::qwen4exp {

struct Shape {
    int embd;          ///< hidden size
    int heads;         ///< attention query heads (head width 256, two KV heads)
    int gdn_v;         ///< GDN value heads (key heads 16, head width 128)
    int idx_dim;       ///< indexer head width (4 query heads, one key head)
    int ff;            ///< routed (and shared) expert width
    int lr;            ///< hyper-connection low rank
    int ple_dim;       ///< width of one n-gram table row: a sixteenth of the hidden size
    int n_expert;      ///< the shape's own model's experts per layer: the fused router's width (a pruned pack has fewer)
    int top_k;         ///< the shape's own model's picks per token: the fused router's
    constexpr int conv() const { return 2 * 128 * 16 + 128 * gdn_v; }   ///< GDN conv channels
    constexpr int value() const { return 128 * gdn_v; }                 ///< GDN value width (equals heads * 256)
    constexpr int hc_dim() const { return 4 * embd; }                   ///< the four residual streams
    constexpr bool operator==(const Shape&) const = default;
};
inline constexpr Shape kFlash{2560, 24, 48, 128, 640, 320, 160, 512, 10};
inline constexpr Shape kA3b{2048, 16, 32, 128, 512, 256, 128, 256, 8};
static_assert(kFlash.value() == kFlash.heads * 256 && kA3b.value() == kA3b.heads * 256,
              "the attention output and the GDN output share buffers of one width");
static_assert(kFlash.ple_dim * 16 == kFlash.embd && kA3b.ple_dim * 16 == kA3b.embd, "sixteen n-gram rows make one hidden vector");

/// Every shape built in, by index.  Each kernel file built per shape has one case per entry here and a `static_assert`
/// on kShapeCount: a new shape is a row here and a case there.
inline constexpr Shape kShapes[] = {kFlash, kA3b};
inline constexpr int kShapeCount = (int) (sizeof kShapes / sizeof kShapes[0]);
inline constexpr int kFlashShape = 0, kA3bShape = 1;

/// The shape the loaded pack runs on (Flash-Next's until a load selects another); one model per process.
inline int& active_shape_index_ref() {
    static int index = kFlashShape;
    return index;
}
inline int shape_index() { return active_shape_index_ref(); }
inline const Shape& active_shape() { return kShapes[shape_index()]; }
inline bool shape_is_flash() { return shape_index() == kFlashShape; }

}  // namespace basalt::models::qwen4exp
