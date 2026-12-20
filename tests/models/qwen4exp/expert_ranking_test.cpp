#include "expert_ranking.hpp"

#include <cstdio>
#include <random>

using namespace qwada::models::qwen4exp::serve;

namespace {
struct Peer {
    bool on;
    bool valid() const { return on; }
    bool has(int layer, int e) const { return on && (layer + e) % 3 == 0; }
};

// Fully sort the two sets of eligible promotions independently. Remove a victim as soon as it is used.
bool check_round(int layers, int width, size_t base, bool boosted, Peer peer, std::mt19937& rng, int pattern) {
    const int n = layers * width;
    std::vector<float> u(n);
    std::vector<int32_t> res(n), profile(n);
    constexpr float scores[] = {0, 0, 0.25f, 0.5f, 0.99f, 1, 1.25f, 1.5f, 2, 4, 12, 17};
    for (int i = 0; i < n; ++i) {
        res[i] = (pattern == 0 || (pattern != 1 && rng() % 2)) ? i : -1;
        profile[i] = (int32_t) (rng() % 5);
        u[i] = pattern == 2 ? (res[i] < 0 ? 1.0f : 0.0f) : scores[rng() % 12];
    }
    std::vector<LayerScore> cand(width), vict(width);
    for (int l = 0; l < layers; ++l) {
        const int off = l * width;
        const auto counts = layer_scores(u.data() + off, res.data() + off, width, cand.data(), vict.data());
        std::vector<LayerScore> in, out;
        for (int e = 0; e < width; ++e) {
            if (res[off + e] >= 0) out.emplace_back(u[off + e], e);
            else if (u[off + e] >= 2.0f) in.emplace_back(u[off + e], e);
        }
        if (counts != std::make_pair(in.size(), out.size()) || !std::equal(in.begin(), in.end(), cand.begin()) ||
            !std::equal(out.begin(), out.end(), vict.begin())) return false;
    }
    const size_t limit = base * (boosted ? 4 : 2);
    std::vector<ExpertSwap> swaps;
    rank_across(swaps, u, res, profile, width, peer, 10.0f, base, limit);
    using Key = std::tuple<float, int32_t, int>;
    std::vector<Key> high, low, victims;
    for (int i = 0; i < n; ++i) {
        const bool held = peer.has(i / width, i % width);
        if (res[i] >= 0) victims.emplace_back(-u[i], profile[i], i);
        else if (u[i] >= 1.5f) high.emplace_back((held ? 10.0f : 0.0f) - u[i], profile[i], i);
        else if (u[i] >= 1.0f && !held) low.emplace_back(-u[i], profile[i], i);
    }
    std::sort(victims.begin(), victims.end());
    size_t k = 0;
    auto match = [&](std::vector<Key>& entries, size_t stop, float gap) {
        std::sort(entries.begin(), entries.end());
        for (const auto& entry : entries) {
            if (k >= stop || victims.empty()) break;
            const int i = std::get<2>(entry), j = std::get<2>(victims.back());
            const float score = -std::get<0>(entry);
            if ((gap == 1.0f && u[j] >= 0.5f) || score < u[j] + gap) break;
            if (k >= swaps.size()) return false;
            const auto& s = swaps[k++];
            if (s.layer != i / width || s.in != i % width || s.lout != j / width || s.out != j % width ||
                s.gain != score - u[j]) return false;
            victims.pop_back();
        }
        return true;
    };
    return match(high, limit, 1.5f) && match(low, std::min(base, k + 16), 1.0f) && k == swaps.size();
}
}  // namespace

int main() {
    std::mt19937 rng(13);
    for (int t = 0; t < 256; ++t) {
        const bool full = t < 16;
        if (!check_round(full ? 40 : 5, full ? 256 : 32, full ? 160 : t % 23,
                         (t & 1) != 0, Peer{(t & 2) != 0}, rng, t % 7)) {
            std::printf("expert ranking mismatch in round %d\n", t);
            return 1;
        }
    }
    return 0;
}
