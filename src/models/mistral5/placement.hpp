// src/models/mistral5/placement.hpp - which experts hold a VRAM slot: a score for each from the shipped ranking and the rows
// that chose it lately, the slots' holders, and the moves that bring the best ones in. Host bookkeeping only.
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace qwada::models::mistral5 {

class Placement {
public:
    /// An expert to copy into a free slot; `out`: the expert of its layer that leaves once it is in (-1: none).
    struct Move {
        int32_t slot = 0;
        int layer = 0, e = 0, out = -1;
    };

    /// `order`: the experts, best first; the first `slots` - `spare` take the slots in order. The first `fixed` slots never
    /// change hands. Each layer keeps the number of slots it starts with, until
    /// resize().
    void init(int n_layers, int n_expert, const std::vector<std::pair<int32_t, int32_t>>& order, int64_t slots, int64_t fixed,
              int64_t spare);

    int64_t slots() const { return (int64_t) held_.size(); }
    /// The slot of a layer's expert, -1 without one.
    int32_t slot_of(int layer, int e) const { return at_[key(layer, e)]; }
    /// `n` more rows of a layer were routed, counts[e] of them to expert e; older rows weigh less.
    void saw(int layer, const int32_t* counts, int64_t n);

    /// The most experts of a layer without a slot once the last `n` slots are lent, and that loan: their holders lose them.
    int most_off(int64_t n) const;
    void lend(int64_t n);
    void give_back() { lent_ = 0; }

    /// An expert's blob to copy to another slot.
    struct Carry {
        int32_t from = 0, to = 0;
    };
    /// The slots become the first `n` (at least the fixed ones; none is lent). Fewer: the layers give up their worst holders
    /// in equal parts, and the others from there on move below, their blobs carried over before the slots go. More: the new
    /// ones are free.
    std::vector<Carry> resize(int64_t n);

    /// Up to `most` moves into free slots of layers that hold fewer than their number, best experts first.
    std::vector<Move> fills(int most) const;
    /// Up to `most` exchanges worth their copy, at most one a layer.
    std::vector<Move> swaps(int most) const;
    /// The copies are in: the experts hold their slots, and those of the ones that leave are free.
    void done(const std::vector<Move>& moves);
    /// The slot of the layer's worst holder that counts[] has no row for, now expert e's; -1 when all are worth more than e.
    int32_t claim(int layer, int e, const int32_t* counts);

private:
    size_t key(int layer, int e) const { return (size_t) layer * n_expert_ + e; }
    float score(size_t k) const { return recent_[k] + prior_[k]; }
    std::vector<int32_t> free_slots() const;
    void put(int32_t slot, int layer, int e);
    void drop(int32_t slot);
    void share(int64_t slots);

    int n_layers_ = 0, n_expert_ = 0;
    int64_t fixed_ = 0, lent_ = 0, spare_ = 0;
    std::vector<int32_t> at_;            // [layer][expert] its slot, -1
    std::vector<int32_t> held_;          // [slot] the holder's key, -1
    std::vector<int> on_, quota_;        // [layer] the slots it holds, and those it is due
    std::vector<float> prior_, recent_;  // [layer][expert]
};

}  // namespace qwada::models::mistral5
