// src/spec/block_length.cpp - see include/qwada/spec/block_length.hpp.
#include "qwada/spec/block_length.hpp"

#include "qwada/spec/draft_policy.hpp"

#include <algorithm>

namespace qwada::spec {
namespace {

// Confidence bin upper edges, and each bin's acceptance rate before any window: measured on DFlash2 windows that
// verified the whole block, greedy and sampled.  Worth kPriorN observations.
constexpr float kEdge[BlockLength::kBins] = {0.3f, 0.5f, 0.7f, 0.8f, 0.9f, 0.95f, 0.98f, 0.99f, 0.995f, 2.0f};
constexpr double kPrior[BlockLength::kBins] = {0.16, 0.32, 0.5, 0.65, 0.77, 0.86, 0.93, 0.95, 0.97, 0.997};
constexpr double kPriorN = 8.0;
constexpr double kDecay = 0.995;        // per counted draft: older windows fade
constexpr double kStartThreshold = 0.3; // chance required without a usable cost estimate
constexpr double kMaxThreshold = 0.7;   // keep sampling likely prefixes even after a slow wide window

}  // namespace

int BlockLength::bin(float conf) {
    int b = 0;
    while (b < kBins - 1 && conf >= kEdge[b]) ++b;
    return b;
}

double BlockLength::rate(float conf, bool head) const {
    const int b = bin(conf), t = head ? 1 : 0;
    return (held_[t][b] + kPriorN * kPrior[b]) / (seen_[t][b] + kPriorN);
}

double BlockLength::min_chance(const DraftPolicy& costs) {
    const double token = costs.token_cost_ms(), speed = costs.tokens_per_ms();
    return token > 0 && speed > 0 ? std::min(speed * token, kMaxThreshold) : kStartThreshold;
}

int BlockLength::choose(const float* conf, int n, const DraftPolicy& costs, bool head) const {
    const double need = min_chance(costs);
    double chance = 1.0;
    int k = 0;
    for (; k < n; ++k) {
        chance *= rate(conf[k], head && k == 0);
        if (chance < need) break;
    }
    return k;
}

void BlockLength::count(float conf, bool held, bool head) {
    auto& h = held_[head ? 1 : 0];
    auto& s = seen_[head ? 1 : 0];
    for (int b = 0; b < kBins; ++b) {
        h[b] *= kDecay;
        s[b] *= kDecay;
    }
    const int b = bin(conf);
    h[b] += held ? 1.0 : 0.0;
    s[b] += 1.0;
}

void BlockLength::observe(const float* conf, int n, int offered, int accepted, bool next_held, bool head) {
    for (int j = 0; j < offered && j <= accepted; ++j) count(conf[j], j < accepted, head && j == 0);
    if (accepted == offered && offered < n) count(conf[offered], next_held, head && offered == 0);
}

}  // namespace qwada::spec
