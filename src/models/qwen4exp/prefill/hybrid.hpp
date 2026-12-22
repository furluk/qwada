#pragma once

#include "qwada/core/diag.hpp"
#include "qwada/models/qwen4exp/shape.hpp"
#include <cstdint>

namespace qwada::prefill {

inline int64_t hybrid_limit() {
    const double rows = core::exp_flag("prefill_hybrid_max");
    return models::qwen4exp::shape_is_flash() && rows >= 6144 && rows <= 8192 ? (int64_t) rows : 0;
}

// Layout sizing, borrowing and execution must agree for the entire read.
// Keep the override off other threads and out of long-chunk scratch sizing.
class HybridChunk {
    inline static thread_local int64_t threshold_ = 0;
    const int64_t saved_ = threshold_;
public:
    HybridChunk() = default;
    HybridChunk(const HybridChunk&) = delete;
    ~HybridChunk() { threshold_ = saved_; }
    void enable(int64_t capacity) { threshold_ = capacity + 1; }
    void cancel() { threshold_ = saved_; }
    static int64_t threshold(int64_t base) { return threshold_ ? threshold_ : base; }
};

}  // namespace qwada::prefill
