#pragma once

#include <algorithm>
#include <cstdint>

namespace qwada::models::qwen4exp::serve {

// Idle scratch must leave room for decode as well as respect the configured reserve.
inline bool can_keep_prompt(uint64_t bytes, double limit_mib, uint64_t free, int reserve_mib) {
    constexpr uint64_t mib = 1ull << 20;
    return bytes > 0 && bytes <= limit_mib * mib && free >= (uint64_t) std::max(1024, reserve_mib) * mib;
}

// The negative reserve is spent once, at load. The driver can report zero free even after a release.
struct ElasticBudget {
    static constexpr int64_t mib = 1ll << 20;
    int64_t initial = 0, limit = 0, reserve = 0;

    void start(int64_t used, int64_t free, int64_t reserve_mib) {
        initial = used;
        reserve = reserve_mib * mib;
        limit = used + std::max<int64_t>(0, free - std::max(reserve, 512 * mib));
    }

    // A negative result asks the cache to release extra segments before the next mapping.
    int64_t room(int64_t used, int64_t free, int64_t card = -1) const {
        int64_t spare = limit - used;
        if (reserve >= 0) spare = std::min(spare, free - reserve);
        else spare = std::min(spare, std::max(initial - used, free - 512 * mib));
        if (card >= 0) spare = std::min(spare, card - 128 * mib);
        return spare;
    }
};

}  // namespace qwada::models::qwen4exp::serve
