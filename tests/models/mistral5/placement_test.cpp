// The experts' placement (CPU): random routing, prompts, loans and exchanges against a plain model of the slots.
#include "models/mistral5/placement.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

using qwada::models::mistral5::Placement;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("  %-90s %s\n", what, ok ? "PASS" : "FAIL");
    failures += !ok;
}

constexpr int kLayers = 5, kExperts = 64, kSlots = 150, kFixed = 32, kSpare = 4;   // layer 4 fills the fixed slots first

std::vector<std::pair<int32_t, int32_t>> ranking() {
    std::vector<std::pair<int32_t, int32_t>> o;
    for (int e = 0; e < kExperts; ++e) o.emplace_back(4, e);
    for (int e = kExperts - 1; e >= 0; --e)
        for (int l = 0; l < 4; ++l) o.emplace_back(l, e);
    return o;
}
int held(const Placement& p, int layer) {
    int n = 0;
    for (int e = 0; e < kExperts; ++e) n += p.slot_of(layer, e) >= 0;
    return n;
}
bool distinct(const Placement& p) {
    std::set<int32_t> s;
    for (int l = 0; l < kLayers; ++l)
        for (int e = 0; e < kExperts; ++e)
            if (const int32_t at = p.slot_of(l, e); at >= 0 && (at >= kSlots || !s.insert(at).second)) return false;
    return true;
}
}  // namespace

int main() {
    Placement p;
    p.init(kLayers, kExperts, ranking(), kSlots, kFixed, kSpare);
    std::vector<int> start;
    for (int l = 0; l < kLayers; ++l) start.push_back(held(p, l));
    check(start[4] == kExperts && start[0] == (kSlots - kSpare - kExperts + 3) / 4 && p.slot_of(0, kExperts - 1) >= 0 &&
              p.slot_of(0, 0) < 0 && distinct(p), "the ranking's best take the slots, the spare ones stay free");
    check(p.fills(100).empty() && p.swaps(100).empty(), "nothing to move without rows");

    // a layer's rows choose experts the ranking has last
    std::vector<int32_t> c(kExperts, 0);
    for (int e = 0; e < 6; ++e) c[(size_t) e] = 40;
    p.saw(1, c.data(), 40);
    auto m = p.swaps(100);
    check(m.size() == 1 && m[0].layer == 1 && m[0].e < 6 && p.slot_of(1, m[0].out) >= 0 && p.slot_of(1, m[0].e) < 0,
          "one exchange a layer, the holders unchanged until it is done");
    const int32_t left = p.slot_of(1, m[0].out);
    p.done(m);
    check(p.slot_of(1, m[0].e) == m[0].slot && p.slot_of(1, m[0].out) < 0 && held(p, 1) == start[1] && distinct(p),
          "done: the new holder is in, the old one out");
    for (int i = 0; i < 20; ++i) p.done(p.swaps(100));
    bool in = true;
    for (int e = 0; e < 6; ++e) in = in && p.slot_of(1, e) >= 0;
    check(in && p.swaps(100).empty() && left >= 0, "the exchanges end with every chosen expert in");

    std::fill(c.begin(), c.end(), 0);
    c[3] = 50, c[4] = 50, c[(size_t) kExperts - 1] = 1;
    p.saw(2, c.data(), 50);
    const std::vector<int> need = p.missing(2, 2);
    check(need.size() == 2 && need[0] == 4 && need[1] == 3, "missing: the best experts without a slot first");
    Placement::Holders holders = p.holders(2, c.data());
    const int32_t s = p.claim(2, 3, holders);
    check(s >= kFixed && p.slot_of(2, 3) == s && held(p, 2) == start[2] && p.slot_of(2, kExperts - 1) >= 0 && distinct(p),
          "a claim takes an unchosen holder's slot");
    check(p.claim(2, 5, holders) < 0, "an expert worth less than every holder claims nothing");

    const int off = p.most_off(40);
    p.lend(40);
    int most = 0;
    for (int l = 0; l < kLayers; ++l) most = std::max(most, kExperts - held(p, l));
    bool kept = true;
    for (int l = 0; l < kLayers; ++l)
        for (int e = 0; e < kExperts; ++e) kept = kept && p.slot_of(l, e) < kSlots - 40;
    check(most == off && kept, "a loan takes the last slots");
    p.give_back();
    m = p.fills(10);
    check(m.size() == 10, "fills keep to their limit");
    for (; !m.empty(); m = p.fills(10)) p.done(m);
    bool full = true;
    for (int l = 0; l < kLayers; ++l) full = full && held(p, l) == start[(size_t) l];
    check(full && distinct(p) && p.slot_of(2, 3) >= 0, "after the loan every layer holds as many as before, the chosen among them");

    std::mt19937 rng(5);
    bool ok = true;
    for (int i = 0; i < 3000 && ok; ++i) {
        const int l = (int) (rng() % 5);
        for (int32_t& v : c) v = rng() % 8 == 0 ? (int32_t) (rng() % 9) : 0;
        p.saw(l, c.data(), 1 + (int) (rng() % 30));
        if (rng() % 3 == 0 && l < 4)
            if (const int e = (int) (rng() % kExperts); p.slot_of(l, e) < 0) {
                Placement::Holders of = p.holders(l, c.data());
                p.claim(l, e, of);
            }
        if (rng() % 10 == 0) p.lend((int64_t) (rng() % 100)), p.give_back();
        const auto f = p.fills((int) (rng() % 40));
        const auto x = f.empty() ? p.swaps(1 + (int) (rng() % 6)) : f;
        for (const auto& v : x) ok = ok && v.slot >= kFixed && v.slot < kSlots && p.slot_of(v.layer, v.e) < 0;
        p.done(x);
        ok = ok && distinct(p);
        for (int e = 0; e < kFixed; ++e) ok = ok && p.slot_of(4, e) == e;
        for (int j = 0; j < kLayers; ++j) ok = ok && held(p, j) <= start[(size_t) j];
    }
    check(ok, "3,000 random steps: one holder a slot, the fixed slots untouched, no layer above its share");

    // fewer slots and more again: what each slot holds follows the blobs carried
    p.init(kLayers, kExperts, ranking(), kSlots, kFixed, kSpare);
    std::vector<int> blob((size_t) kSlots, -1);
    const auto fill = [&](const std::vector<Placement::Move>& moves) {
        for (const auto& v : moves) blob[(size_t) v.slot] = v.layer * kExperts + v.e;
        p.done(moves);
    };
    for (int l = 0; l < kLayers; ++l)
        for (int e = 0; e < kExperts; ++e)
            if (const int32_t at = p.slot_of(l, e); at >= 0) blob[(size_t) at] = l * kExperts + e;
    std::fill(c.begin(), c.end(), 0);
    c[1] = c[2] = 90;
    p.saw(0, c.data(), 90);
    for (int i = 0; i < 4; ++i) fill(p.swaps(100));
    const auto down = p.resize(100);
    std::set<int32_t> to;
    bool below = true;
    for (const auto& v : down) {
        below = below && v.from >= 100 && v.to < 100 && to.insert(v.to).second;
        blob[(size_t) v.to] = blob[(size_t) v.from];
    }
    check(below && !down.empty() && p.slots() == 100 && held(p, 4) == kExperts && held(p, 0) == 8 && held(p, 3) == 8 &&
              p.slot_of(0, 1) >= 0 && p.slot_of(0, 2) >= 0 && distinct(p),
          "fewer slots: equal parts of them, the most chosen kept, the last slots' blobs carried below");
    ok = true;
    int64_t n = 100;
    for (int i = 0; i < 3000 && ok; ++i) {
        for (int32_t& v : c) v = rng() % 8 == 0 ? (int32_t) (rng() % 9) : 0;
        p.saw((int) (rng() % 5), c.data(), 1 + (int) (rng() % 30));
        if (rng() % 4 == 0) {
            n = kExperts + kSpare + (int64_t) (rng() % (kSlots - kExperts - kSpare + 1));
            for (const auto& v : p.resize(n)) blob[(size_t) v.to] = blob[(size_t) v.from];
        }
        const auto f = p.fills(1 + (int) (rng() % 40));
        fill(f.empty() ? p.swaps(1 + (int) (rng() % 6)) : f);
        int all = 0;
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e)
                if (const int32_t at = p.slot_of(l, e); at >= 0) ++all, ok = ok && at < n && blob[(size_t) at] == l * kExperts + e;
        ok = ok && distinct(p) && all <= n - kSpare && held(p, 4) == kExperts;
    }
    check(ok, "3,000 random steps with other numbers of slots: every holder's blob is in its slot, the spare ones stay free");
    p.resize(kSlots);
    for (auto f = p.fills(100); !f.empty(); f = p.fills(100)) fill(f);
    full = true;
    for (int l = 0; l < kLayers; ++l) full = full && std::abs(held(p, l) - start[(size_t) l]) <= 1;
    check(full, "all slots again: the layers' first shares");

    // experts in two parts, the second worth less: it is never in without the first, loans aside
    constexpr int kHalves = 2 * kExperts;
    Placement h;
    h.init(kLayers, kExperts, ranking(), 2 * kSlots, 2 * kFixed, kSpare, 2, 0.3f);
    const auto pairs = [&] {
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e)
                if (h.slot_of(l, 2 * e + 1) >= 0 && h.slot_of(l, 2 * e) < 0) return false;
        return true;
    };
    const auto count = [&](int layer, int part) {
        int all = 0;
        for (int e = 0; e < kExperts; ++e) all += h.slot_of(layer, 2 * e + part) >= 0;
        return all;
    };
    bool first = true;
    for (int i = 0; i < 2 * kFixed; ++i) first = first && h.slot_of(4, i) == i;
    check(first && pairs() && count(0, 0) > count(0, 1), "two parts: the fixed slots by expert, elsewhere more first parts than second ones");
    std::fill(c.begin(), c.end(), 0);
    c[0] = 40;
    h.saw(0, c.data(), 40);
    m = h.swaps(100);
    check(m.size() == 2 && m[0].e == 0 && m[1].e == 1, "two parts: both of an expert chosen often come in, the first one first");
    h.done(m);
    ok = pairs();
    for (int i = 0; i < 3000 && ok; ++i) {
        const int l = (int) (rng() % 5), e = (int) (rng() % kExperts);
        for (int32_t& v : c) v = rng() % 8 == 0 ? (int32_t) (rng() % 9) : 0;
        h.saw(l, c.data(), 1 + (int) (rng() % 30));
        const std::vector<int> need = h.missing(l, 1 + (int) (rng() % 40));
        bool both = false;   // the experts without either part come last
        for (const int i : need) {
            const bool none = h.slot_of(l, i / 2 * 2) < 0;
            ok = ok && h.slot_of(l, i) < 0 && (none || !both);
            both = both || none;
        }
        Placement::Holders of = h.holders(l, c.data());
        if (rng() % 3 == 0 && h.slot_of(l, 2 * e) < 0) h.claim(l, 2 * e, of);
        if (rng() % 3 == 0 && h.slot_of(l, 2 * e) >= 0 && h.slot_of(l, 2 * e + 1) < 0) h.claim(l, 2 * e + 1, of);
        const auto f = h.fills((int) (rng() % 40));
        h.done(f.empty() ? h.swaps(1 + (int) (rng() % 6)) : f);
        std::set<int32_t> slots;
        for (int k = 0; k < kLayers; ++k)
            for (int j = 0; j < kHalves; ++j)
                if (const int32_t at = h.slot_of(k, j); at >= 0) ok = ok && slots.insert(at).second;
        ok = ok && pairs();
    }
    check(ok, "two parts, 3,000 random steps: one holder a slot, no second part without its first");
    std::printf("mistral5_placement_test: %d failures\n", failures);
    return failures != 0;
}
