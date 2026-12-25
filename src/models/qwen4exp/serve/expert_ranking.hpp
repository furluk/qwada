#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <tuple>
#include <utility>
#include <vector>

namespace qwada::models::qwen4exp::serve {

// Preserve expert order within each list, including equal scores at the selection boundary.
using LayerScore = std::pair<float, int32_t>;
inline std::pair<size_t, size_t> layer_scores(const float* usage, const int32_t* resident, int32_t width,
                                               LayerScore* candidates, LayerScore* victims) {
    size_t nc = 0, nv = 0;
    for (int32_t e = 0; e < width; ++e) {
        victims[nv] = {usage[e], e};
        nv += resident[e] >= 0;
        candidates[nc] = {usage[e], e};
        nc += (resident[e] < 0) & (usage[e] >= 2.0f);
    }
    return {nc, nv};
}

struct ExpertSwap { float gain; int32_t layer, in, out, lout; };

// All slots have the same size. Rank the missing experts against the cheapest residents across layers.
template <class Peer>
void rank_across(std::vector<ExpertSwap>& swaps, const std::vector<float>& usage,
                 const std::vector<int32_t>& resident, const std::vector<int32_t>& profile,
                 int32_t width, const Peer& peer, float margin, size_t base, size_t limit) {
    swaps.clear();
    constexpr float floor = 1.5f, once = 1.0f;
    constexpr size_t extra = 16;
    struct Entry { float u; int32_t id; };
    // Compact into opposite ends. An expert belongs to at most one side.
    std::vector<Entry> work(resident.size());
    size_t nc = 0, nv = 0;
    for (size_t i = 0; i < resident.size(); ++i) {
        const Entry item{usage[i], (int32_t) i};
        work[nc] = item;
        work[work.size() - 1 - nv] = item;
        nc += (resident[i] < 0) & (usage[i] >= once);
        nv += resident[i] >= 0;
    }
    if (!nc || !nv) return;
    auto cand = work.begin(), end = cand + (ptrdiff_t) nc, vict = work.end() - (ptrdiff_t) nv;
    auto low = std::partition(cand, end, [](const Entry& x) { return x.u >= floor; });
    if (peer.valid()) {
        auto held = [&](const Entry& x) { return peer.has(x.id / width, x.id % width); };
        for (auto it = cand; it != low; ++it)
            if (held(*it)) it->u -= margin;
        end = std::remove_if(low, end, held);
    }
    auto hotter = [&](const Entry& a, const Entry& b) {
        return a.u != b.u ? a.u > b.u : std::tie(profile[a.id], a.id) < std::tie(profile[b.id], b.id);
    };
    const size_t main = std::min({(size_t) (low - cand), nv, limit});
    const size_t more = std::min(extra, (size_t) (end - low));
    const size_t needed = std::min(nv, main + more);
    std::partial_sort(vict, vict + (ptrdiff_t) needed, work.end(),
                      [&](const Entry& a, const Entry& b) { return hotter(b, a); });
    std::sort(cand, low, hotter);
    auto append = [&](const Entry& in, const Entry& out) {
        swaps.push_back({in.u - out.u, in.id / width, in.id % width, out.id % width, out.id / width});
    };
    // Pairing descending demand with ascending cost already gives descending gain.
    for (size_t i = 0; i < main; ++i) {
        if (cand[i].u < vict[i].u + floor) break;
        append(cand[i], vict[i]);
    }
    // Spend spare capacity on experts routed once. The unused victims form a sorted suffix.
    if (swaps.size() >= base || !more) return;
    const size_t count = std::min({more, base - swaps.size(), nv - swaps.size()});
    std::partial_sort(low, low + (ptrdiff_t) count, end, hotter);
    for (size_t i = 0; i < count; ++i) {
        const auto& out = vict[swaps.size()];
        if (out.u >= floor - once || low[i].u < out.u + once) break;
        append(low[i], out);
    }
}

// Layers whose experts have the same size can take each other's slots: one pool of layers per size.
inline std::vector<std::vector<int32_t>> slot_pools(const std::vector<int64_t>& blob_bytes) {
    std::vector<std::vector<int32_t>> pools;
    std::vector<int64_t> size;
    for (size_t l = 0; l < blob_bytes.size(); ++l) {
        const size_t p = (size_t) (std::find(size.begin(), size.end(), blob_bytes[l]) - size.begin());
        if (p == size.size()) { size.push_back(blob_bytes[l]); pools.emplace_back(); }
        pools[p].push_back((int32_t) l);
    }
    return pools;
}

// Each pool's missing experts against its cheapest residents, all pools by descending gain.
inline void rank_pools(std::vector<ExpertSwap>& swaps, const std::vector<float>& score, const std::vector<int32_t>& resident,
                       const std::vector<std::vector<int32_t>>& pools, int32_t width) {
    constexpr float least = 2.0f, margin = 1.5f;
    swaps.clear();
    std::vector<LayerScore> cand, vict;
    for (const std::vector<int32_t>& pool : pools) {
        cand.clear();
        vict.clear();
        for (const int32_t l : pool)
            for (int32_t i = l * width; i < (l + 1) * width; ++i) {
                if (resident[(size_t) i] >= 0) vict.emplace_back(score[(size_t) i], i);
                else if (score[(size_t) i] >= least) cand.emplace_back(score[(size_t) i], i);
            }
        const size_t n = std::min(cand.size(), vict.size());
        std::partial_sort(cand.begin(), cand.begin() + (ptrdiff_t) n, cand.end(), [](const LayerScore& a, const LayerScore& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) n, vict.end());
        for (size_t i = 0; i < n && cand[i].first >= vict[i].first + margin; ++i)
            swaps.push_back({cand[i].first - vict[i].first, cand[i].second / width, cand[i].second % width,
                             vict[i].second % width, vict[i].second / width});
    }
    std::stable_sort(swaps.begin(), swaps.end(), [](const ExpertSwap& a, const ExpertSwap& b) { return a.gain > b.gain; });
}

// How often each expert is used in the long run: the mean over blocks of rounds of the block's log counts, each block
// at unit length.  `prior` is relative to the last expert that would fit its pool's slots, so it adds to the recent
// counts at any length of history.  It counts only as far as the recent use resembles the mean: a history of one topic
// must not hold its experts against another.
struct LongRunUsage {
    static constexpr int kBlock = 48;
    static constexpr float kMost = 4.0f;
    static constexpr double kUnlike = 0.6, kAlike = 0.9;   // the cosines at which the prior counts not at all, and fully
    std::vector<float> block, sum, prior;
    int rounds = 0;

    /// How far the prior counts for these decayed counts, 0 to 1.
    float weight(const std::vector<float>& usage, float fresh) const {
        if (sum.size() != usage.size()) return 0.0f;
        double dot = 0.0, uu = 0.0, ss = 0.0;
        for (size_t i = 0; i < usage.size(); ++i) {
            const double s = sum[i];
            ss += s * s;
            if (usage[i] <= 0.0f) continue;
            const double u = std::log1p(usage[i] * fresh * (float) kBlock);
            dot += u * s;
            uu += u * u;
        }
        if (uu <= 0.0 || ss <= 0.0) return 0.0f;
        return (float) std::clamp((dot / std::sqrt(uu * ss) - kUnlike) / (kAlike - kUnlike), 0.0, 1.0);
    }

    /// One round's decayed counts, `fresh` being the share of them a round adds.
    void add(const std::vector<float>& usage, float fresh, const std::vector<int32_t>& resident,
             const std::vector<std::vector<int32_t>>& pools, int32_t width) {
        if (block.size() != usage.size()) {
            block.assign(usage.size(), 0.0f);
            sum = prior = block;
            rounds = 0;
        }
        for (size_t i = 0; i < usage.size(); ++i) block[i] += usage[i];
        if (++rounds % kBlock != 0) return;
        double sq = 0.0;
        for (float& b : block) {
            b = std::log1p(b * fresh);
            sq += (double) b * b;
        }
        const float unit = sq > 0.0 ? (float) (1.0 / std::sqrt(sq)) : 0.0f;
        for (size_t i = 0; i < block.size(); ++i) {
            sum[i] += block[i] * unit;
            block[i] = 0.0f;
        }
        std::vector<float> order;
        for (const std::vector<int32_t>& pool : pools) {
            order.clear();
            size_t slots = 0;
            for (const int32_t l : pool)
                for (int32_t i = l * width; i < (l + 1) * width; ++i) {
                    order.push_back(sum[(size_t) i]);
                    slots += resident[(size_t) i] >= 0;
                }
            slots = std::min(slots, order.size() - 1);
            std::nth_element(order.begin(), order.begin() + (ptrdiff_t) slots, order.end(), std::greater<float>());
            const float last = order[slots];
            for (const int32_t l : pool)
                for (size_t i = (size_t) l * (size_t) width; i < (size_t) (l + 1) * (size_t) width; ++i)
                    prior[i] = last > 0.0f ? std::min(kMost, sum[i] / last) : sum[i] > 0.0f ? 1.0f : 0.0f;
        }
    }
};

}  // namespace qwada::models::qwen4exp::serve
