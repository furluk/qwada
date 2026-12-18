// qwada/program/serve/loan_moves.cpp - see loan_moves.hpp.
#include "qwada/models/qwen4exp/shared_names.hpp"
#include "loan_moves.hpp"

#include <algorithm>

namespace qwada::models::qwen4exp::serve {

CacheRefill plan_cache_refill(const std::vector<LentEntry>& evicted, int64_t live, int64_t n_expert,
                              bool across, std::vector<RefillSource> sources, const std::vector<float>& use) {
    CacheRefill plan;
    const auto score = [&](int32_t i) { return use.empty() ? 0.0f : use[(size_t) i]; };
    std::vector<int32_t> empty;
    for (const auto& [i, slot] : evicted) {
        if (slot >= live) { plan.pending.emplace_back(i, slot); continue; }
        int32_t pick = i;
        if (sources[(size_t) i] == RefillSource::unavailable) {
            pick = -1;
            const int64_t first = i / n_expert * n_expert;
            for (int64_t j = first; j < first + n_expert; ++j)
                if (sources[(size_t) j] == RefillSource::available && (pick < 0 || score((int32_t) j) > score(pick)))
                    pick = (int32_t) j;
        }
        if (pick >= 0) {
            plan.fills.emplace_back(pick, slot);
            sources[(size_t) pick] = RefillSource::unavailable;
        } else if (across) {
            empty.push_back(slot);
        }
    }
    // Adaptive swaps can change the number of resident experts per layer. Give every
    // layer its usual choices before filling holes from the remaining compatible pool.
    if (!empty.empty()) {
        std::vector<int32_t> misses;
        for (size_t i = 0; i < sources.size(); ++i)
            if (sources[i] == RefillSource::available) misses.push_back((int32_t) i);
        const size_t count = std::min(misses.size(), empty.size());
        std::partial_sort(misses.begin(), misses.begin() + count, misses.end(), [&](int32_t a, int32_t b) {
            return score(a) != score(b) ? score(a) > score(b) : a < b;
        });
        for (size_t k = 0; k < count; ++k) plan.fills.emplace_back(misses[k], empty[k]);
    }
    return plan;
}

LoanSplit split_loan(const std::vector<LentEntry>& lent, int64_t first) {
    LoanSplit s;
    for (const LentEntry& x : lent) (x.second >= first ? s.again : s.back).push_back(x);
    return s;
}

int64_t plan_routed_trades(const float* use, const int32_t* slot, const uint8_t* in_ram, const uint8_t* lent_out,
                           int32_t n, int64_t first, std::vector<RoutedTrade>& out) {
    int64_t routed = 0;
    std::vector<int32_t> hot, cold;
    for (int32_t ex = 0; ex < n; ++ex) {
        if (slot[ex] >= first) {
            if (use[ex] <= 0.0f) continue;
            ++routed;
            if (lent_out == nullptr || lent_out[ex] == 0 || in_ram[ex] != 0) hot.push_back(ex);
        } else if (slot[ex] >= 0 && in_ram[ex] != 0) {
            cold.push_back(ex);
        }
    }
    if (hot.empty() || cold.empty()) return routed;
    std::sort(hot.begin(), hot.end(), [&](int32_t a, int32_t b) { return use[a] > use[b]; });
    std::sort(cold.begin(), cold.end(), [&](int32_t a, int32_t b) {
        return use[a] != use[b] ? use[a] < use[b] : slot[a] > slot[b];   // then the profile's coldest
    });
    for (size_t k = 0; k < hot.size() && k < cold.size() && use[hot[k]] > use[cold[k]]; ++k)
        out.push_back({hot[k], cold[k], slot[hot[k]], slot[cold[k]], lent_out != nullptr && lent_out[hot[k]] != 0});
    return routed;
}

}  // namespace qwada::models::qwen4exp::serve
