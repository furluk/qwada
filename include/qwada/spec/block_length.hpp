// include/qwada/spec/block_length.hpp - how many of a block drafter's proposals a window verifies.
//
// A block drafter (DFlash2, DMTP) drafts its whole block in one pass and gives each draft a confidence: its share of
// the selector's candidate scores.  Draft j joins the window while the chance that drafts 1..j all hold is worth one
// more window token: at least the committed tokens per millisecond times what that token adds to a round (both
// measured by DraftPolicy), capped to keep likely prefixes in the sample. The chance is a product of acceptance rates
// by confidence bin (decayed counts over a prior). A window whose drafts all hold shows, through its next token, whether
// the first draft left out would have held, so the rates of confidences the rule declines keep learning.
#pragma once

#include <array>

namespace qwada::spec {

class DraftPolicy;

class BlockLength {
public:
    static constexpr int kBins = 10;

    /// The drafts to verify of the `n` proposed.  `head`: the first draft is an MTP head's, `conf[0]` its probability,
    /// whose acceptance rates are learned apart from the block's.
    int choose(const float* conf, int n, const DraftPolicy& costs, bool head = false) const;
    /// The least chance of being accepted a draft needs for its row at the current costs.
    static double min_chance(const DraftPolicy& costs);
    /// After a window: `offered` of the `n` proposed drafts were verified and `accepted` held; `next_held`: the window's
    /// next token equals the first draft left out (read only when all offered held and offered < n).
    void observe(const float* conf, int n, int offered, int accepted, bool next_held, bool head = false);
    /// The current acceptance rate of a draft with confidence `conf` (an MTP head's probability with `head`).
    double rate(float conf, bool head = false) const;

private:
    static int bin(float conf);
    void count(float conf, bool held, bool head);

    std::array<std::array<double, kBins>, 2> held_{}, seen_{};   // [block, head]
};

}  // namespace qwada::spec
