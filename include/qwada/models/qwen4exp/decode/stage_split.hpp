// include/qwada/models/qwen4exp/decode/stage_split.hpp - how many of a layer's CPU misses go over PCIe instead.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace qwada::core {

/// Expert bytes a microsecond (GB/s * 1000).  The pool and the staging copy read the same host memory, so each is slower
/// while the other runs.  0: not measured, no expert is staged.
struct StageRates {
    double pool = 0.0;          ///< the CPU pool with the memory to itself
    double pool_beside = 0.0;   ///< the CPU pool while a copy runs
    double link = 0.0;          ///< the copy while the pool runs
};

/// Rounded to steps of an eighth of an octave, so that repeated measurements give the same split.
inline double stage_rate_step(double rate) { return rate > 0.0 ? std::exp2(std::round(std::log2(rate) * 8.0) / 8.0) : 0.0; }

/// [m] the experts to stage of m distinct misses, for m up to `cap`: the count that ends the pool's part and the
/// copy's part soonest.  0 where that saves less than a fifth of the pool's time alone: the window's own reads share the
/// memory too, and a small forecast gain is none.
inline std::vector<int32_t> stage_counts(int64_t blob, const StageRates& r, int cap, int slots) {
    // per layer: the pool's start after its doorbell; the copy's launch, its experts' launches and the wait for them
    constexpr double kPoolFixUs = 15.0, kStageFixUs = 35.0, kWorth = 0.8;
    std::vector<int32_t> out((size_t) cap + 1, 0);
    if (!(r.pool > 0.0) || !(r.pool_beside > 0.0) || !(r.link > 0.0)) return out;
    const double b = (double) blob;
    for (int m = 1; m <= cap; ++m) {
        double best = kWorth * (kPoolFixUs + m * b / r.pool);
        for (int k = 1; k <= std::min(m, slots); ++k) {
            const double copy = k * b / r.link, rest = (m - k) * b, beside = copy * r.pool_beside;
            const double cpu = rest <= beside ? rest / r.pool_beside : copy + (rest - beside) / r.pool;
            const double t = std::max(kPoolFixUs + cpu, kStageFixUs + copy);
            if (t < best) { best = t; out[(size_t) m] = k; }
        }
    }
    return out;
}

}  // namespace qwada::core
