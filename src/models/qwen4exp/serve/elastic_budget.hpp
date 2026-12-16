#pragma once

#include <algorithm>
#include <cstdint>

namespace qwada::models::qwen4exp::serve {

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
