#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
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

}  // namespace qwada::models::qwen4exp::serve
