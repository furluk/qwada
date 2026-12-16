#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwada::models::qwen4exp::serve {

// A prompt unlike recent decode traffic gets a wider set of nonresident candidates.
// The vectors contain nonnegative route counts. Squaring the cosine comparison avoids
// division and leaves zero histories at the ordinary limit.
inline size_t prompt_seed_limit(bool adaptive, const std::vector<float>& usage, const std::vector<uint32_t>& hist) {
    constexpr size_t normal = 32, wide = 320;
    if (!adaptive || usage.size() != hist.size()) return normal;
    double dot = 0, uu = 0, hh = 0;
    for (size_t i = 0; i < hist.size(); ++i) {
        const double u = usage[i], h = hist[i];
        dot += u * h;
        uu += u * u;
        hh += h * h;
    }
    return 9 * dot * dot < uu * hh ? wide : normal;   // cosine similarity below one third
}

}  // namespace qwada::models::qwen4exp::serve
