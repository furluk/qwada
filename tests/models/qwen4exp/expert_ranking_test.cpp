#include "expert_ranking.hpp"

#include <algorithm>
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

// Take the best missing expert and the cheapest resident of its pool, one pair at a time, against the ranking.
bool check_pools(int layers, int width, std::mt19937& rng) {
    const int n = layers * width;
    std::vector<int64_t> bytes(layers);
    for (int64_t& b : bytes) b = 100 + (int64_t) (rng() % 3);
    const auto pools = slot_pools(bytes);
    std::vector<int> seen(layers, 0);
    for (const auto& pool : pools)
        for (const int32_t l : pool)
            if (bytes[l] != bytes[pool[0]] || seen[l]++) return false;
    if (std::count(seen.begin(), seen.end(), 1) != layers) return false;
    std::vector<float> u(n);
    std::vector<int32_t> res(n);
    constexpr float scores[] = {0, 0.5f, 1, 1.99f, 2, 2.5f, 3.5f, 4, 9};
    for (int i = 0; i < n; ++i) {
        u[i] = scores[rng() % 9];
        res[i] = rng() % 3 == 0 ? i : -1;
    }
    std::vector<ExpertSwap> swaps;
    rank_pools(swaps, u, res, pools, width);
    size_t want = 0;
    std::vector<uint8_t> used(n, 0);
    for (const auto& pool : pools)
        for (;;) {
            int in = -1, out = -1;
            for (const int32_t l : pool)
                for (int i = l * width; i < (l + 1) * width; ++i) {
                    if (used[i]) continue;
                    if (res[i] >= 0) { if (out < 0 || u[i] < u[out]) out = i; }
                    else if (u[i] >= 2.0f && (in < 0 || u[i] > u[in])) in = i;
                }
            if (in < 0 || out < 0 || u[in] < u[out] + 1.5f) break;
            used[in] = used[out] = 1;
            ++want;
        }
    if (swaps.size() != want) return false;
    std::vector<uint8_t> moved(n, 0);
    for (size_t k = 0; k < swaps.size(); ++k) {
        const ExpertSwap& s = swaps[k];
        const int in = s.layer * width + s.in, out = s.lout * width + s.out;
        if (bytes[s.layer] != bytes[s.lout] || res[in] >= 0 || res[out] < 0 || moved[in]++ || moved[out]++) return false;
        if (s.gain != u[in] - u[out] || (k > 0 && s.gain > swaps[k - 1].gain)) return false;
    }
    return true;
}

// Experts used often in every block rank above ones used in one block, and nothing counts before a block is full.
bool check_long_run() {
    const std::vector<std::vector<int32_t>> pools = {{0, 1}};
    std::vector<int32_t> res = {0, 1, -1, -1, -1, -1, -1, -1};
    LongRunUsage run;
    for (int block = 0; block < 4; ++block)
        for (int r = 0; r < LongRunUsage::kBlock; ++r) {
            if (block == 0 && std::count(run.prior.begin(), run.prior.end(), 0.0f) != (ptrdiff_t) run.prior.size()) return false;
            std::vector<float> u(8, 0.0f);
            u[2] = u[5] = u[7] = 4.0f;
            u[3] = block == 0 ? 4.0f : 0.0f;
            run.add(u, 0.15f, res, pools, 4);
        }
    std::vector<float> same(8, 0.0f), other(8, 0.0f);
    same[2] = same[5] = same[7] = 4.0f;
    other[0] = other[6] = 4.0f;
    if (run.weight(same, 0.15f) != 1.0f || run.weight(other, 0.15f) != 0.0f || run.weight(std::vector<float>(8, 0.0f), 0.15f) != 0.0f ||
        LongRunUsage{}.weight(same, 0.15f) != 0.0f) return false;
    const auto& p = run.prior;
    return p[2] == 1.0f && p[5] == 1.0f && p[7] == 1.0f && p[3] > 0.0f && p[3] < 1.0f && p[0] == 0.0f && p[6] == 0.0f;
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
    for (int t = 0; t < 256; ++t)
        if (!check_pools(1 + t % 9, 24, rng)) {
            std::printf("slot pool ranking mismatch in round %d\n", t);
            return 1;
        }
    if (!check_long_run()) {
        std::printf("long-run usage mismatch\n");
        return 1;
    }
    return 0;
}
