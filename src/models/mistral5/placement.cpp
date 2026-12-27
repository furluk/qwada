// src/models/mistral5/placement.cpp - see placement.hpp.
#include "models/mistral5/placement.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace qwada::models::mistral5 {

namespace {
constexpr double kHalfLife = 300;   // rows after which a choice counts half
constexpr float kPriorRows = 300;   // the choices a layer's ranking stands for
constexpr float kPriorFlat = 60;    // ranks over which the ranking's weight halves
constexpr float kMargin = 2;        // choices an exchange must gain
}  // namespace

void Placement::init(int n_layers, int n_expert, const std::vector<std::pair<int32_t, int32_t>>& order, int64_t slots, int64_t fixed,
                     int64_t spare) {
    n_layers_ = n_layers, n_expert_ = n_expert;
    fixed_ = fixed, lent_ = 0, spare_ = spare;
    const size_t n = (size_t) n_layers * n_expert;
    at_.assign(n, -1);
    held_.assign((size_t) slots, -1);
    on_.assign((size_t) n_layers, 0);
    prior_.assign(n, 0.0f);
    recent_.assign(n, 0.0f);
    float sum = 0;
    for (int r = 0; r < n_expert; ++r) sum += 1.0f / (kPriorFlat + (float) r);
    std::vector<int> rank((size_t) n_layers, 0);
    for (size_t i = 0; i < order.size(); ++i) {
        const auto [l, e] = order[i];
        prior_[key(l, e)] = kPriorRows / sum / (kPriorFlat + (float) rank[(size_t) l]++);
        if ((int64_t) i < slots - spare) put((int32_t) i, l, e);
    }
    quota_ = on_;
}

void Placement::put(int32_t slot, int layer, int e) {
    held_[(size_t) slot] = (int32_t) key(layer, e);
    at_[key(layer, e)] = slot;
    ++on_[(size_t) layer];
}

void Placement::drop(int32_t slot) {
    int32_t& h = held_[(size_t) slot];
    if (h < 0) return;
    --on_[(size_t) (h / n_expert_)];
    at_[(size_t) h] = -1;
    h = -1;
}

void Placement::saw(int layer, const int32_t* counts, int64_t n) {
    if (n <= 0) return;
    // the rows' order is not known: each weighs their mean
    const double keep = std::exp2(-(double) n / kHalfLife), each = (1 - keep) / ((double) n * (1 - std::exp2(-1 / kHalfLife)));
    float* r = recent_.data() + key(layer, 0);
    for (int e = 0; e < n_expert_; ++e) r[e] = (float) keep * r[e] + (float) each * (float) counts[e];
}

// The layers' numbers for `slots` slots: one fewer or more at a time where most or fewest are due. The layers of the
// fixed slots keep theirs.
void Placement::share(int64_t slots) {
    std::vector<uint8_t> keeps((size_t) n_layers_, 0);
    for (int64_t s = 0; s < fixed_; ++s)
        if (held_[(size_t) s] >= 0) keeps[(size_t) (held_[(size_t) s] / n_expert_)] = 1;
    int64_t due = slots - spare_;
    for (const int q : quota_) due -= q;
    for (; due != 0; due += due < 0 ? 1 : -1) {
        int pick = -1;
        for (int l = 0; l < n_layers_; ++l) {
            const int q = quota_[(size_t) l];
            if (keeps[(size_t) l] || (due < 0 ? q == 0 : q == n_expert_)) continue;
            if (pick < 0 || (due < 0 ? q >= quota_[(size_t) pick] : q < quota_[(size_t) pick])) pick = l;
        }
        if (pick < 0) return;
        quota_[(size_t) pick] += due < 0 ? -1 : 1;
    }
}

std::vector<Placement::Carry> Placement::resize(int64_t n) {
    std::vector<Carry> carried;
    const int64_t had = slots();
    share(n);
    if (n >= had) {
        held_.resize((size_t) n, -1);
        return carried;
    }
    std::vector<std::pair<float, int32_t>> holders;
    for (int l = 0; l < n_layers_; ++l) {
        const int over = on_[(size_t) l] - quota_[(size_t) l];
        if (over <= 0) continue;
        holders.clear();
        for (int e = 0; e < n_expert_; ++e)
            if (const int32_t s = slot_of(l, e); s >= fixed_) holders.emplace_back(score(key(l, e)), s);
        const auto end = holders.begin() + std::min<std::ptrdiff_t>(over, (std::ptrdiff_t) holders.size());
        std::partial_sort(holders.begin(), end, holders.end());
        for (auto h = holders.begin(); h != end; ++h) drop(h->second);
    }
    int64_t to = fixed_;
    for (int64_t s = n; s < had; ++s) {
        const int32_t k = held_[(size_t) s];
        if (k < 0) continue;
        while (to < n && held_[(size_t) to] >= 0) ++to;
        drop((int32_t) s);
        if (to == n) continue;
        put((int32_t) to, k / n_expert_, k % n_expert_);
        carried.push_back({(int32_t) s, (int32_t) to});
    }
    held_.resize((size_t) n);
    return carried;
}

int Placement::most_off(int64_t n) const {
    std::vector<int> on = on_;
    for (size_t s = held_.size() - (size_t) n; s < held_.size(); ++s)
        if (held_[s] >= 0) --on[(size_t) (held_[s] / n_expert_)];
    return n_expert_ - *std::min_element(on.begin(), on.end());
}

void Placement::lend(int64_t n) {
    for (int64_t s = slots() - n; s < slots(); ++s) drop((int32_t) s);
    lent_ = n;
}

std::vector<int32_t> Placement::free_slots() const {
    std::vector<int32_t> f;
    for (int64_t s = fixed_; s < slots() - lent_; ++s)
        if (held_[(size_t) s] < 0) f.push_back((int32_t) s);
    return f;
}

std::vector<Placement::Move> Placement::fills(int most) const {
    std::vector<std::pair<float, size_t>> best, layer;
    for (int l = 0; l < n_layers_; ++l) {
        const int want = quota_[(size_t) l] - on_[(size_t) l];
        if (want <= 0) continue;
        layer.clear();
        for (int e = 0; e < n_expert_; ++e)
            if (slot_of(l, e) < 0) layer.emplace_back(-score(key(l, e)), key(l, e));
        const auto end = layer.begin() + std::min<std::ptrdiff_t>(want, (std::ptrdiff_t) layer.size());
        std::partial_sort(layer.begin(), end, layer.end());
        best.insert(best.end(), layer.begin(), end);
    }
    std::vector<Move> m;
    if (best.empty()) return m;
    std::sort(best.begin(), best.end());
    for (const int32_t s : free_slots()) {
        if (m.size() == best.size() || (int) m.size() >= most) break;
        const size_t k = best[m.size()].second;
        m.push_back({s, (int) (k / n_expert_), (int) (k % n_expert_), -1});
    }
    return m;
}

std::vector<Placement::Move> Placement::swaps(int most) const {
    const std::vector<int32_t> room = free_slots();
    std::vector<std::pair<float, Move>> found;
    if (room.empty()) return {};
    for (int l = 0; l < n_layers_; ++l) {
        float in = -1, out = std::numeric_limits<float>::max();
        Move m{0, l, -1, -1};
        for (int e = 0; e < n_expert_; ++e) {
            const float v = score(key(l, e));
            const int32_t s = slot_of(l, e);
            if (s < 0 && v > in) in = v, m.e = e;
            if (s >= fixed_ && v < out) out = v, m.out = e;
        }
        if (m.e >= 0 && m.out >= 0 && in > out + kMargin) found.emplace_back(in - out, m);
    }
    std::stable_sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<Move> moves;
    for (size_t i = 0; i < std::min({found.size(), room.size(), (size_t) most}); ++i) {
        moves.push_back(found[i].second);
        moves.back().slot = room[i];
    }
    return moves;
}

void Placement::done(const std::vector<Move>& moves) {
    for (const Move& m : moves) {
        if (m.out >= 0) drop(slot_of(m.layer, m.out));
        put(m.slot, m.layer, m.e);
    }
}

int32_t Placement::claim(int layer, int e, const int32_t* counts) {
    int worst = -1;
    float low = score(key(layer, e));
    for (int i = 0; i < n_expert_; ++i)
        if (counts[i] == 0 && slot_of(layer, i) >= fixed_ && score(key(layer, i)) < low) low = score(key(layer, i)), worst = i;
    if (worst < 0) return -1;
    const int32_t s = slot_of(layer, worst);
    drop(s);
    put(s, layer, e);
    return s;
}

}  // namespace qwada::models::mistral5
