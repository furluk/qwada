// include/qwada/spec/draft_policy.hpp - per verify round: the MTP's window, or a lookup (suffix) window?
//
// The suffix drafter (prompt lookup) proposes the tokens that followed an earlier repeat of the context. Taken
// whenever it proposes more than the MTP, it lost 2-8% on ordinary text: a long lookup window costs much more to
// verify than the MTP's usual 3-4 tokens, and it is only worth that when enough of it is accepted. llama.cpp's
// lookup decoding answers the same problem with confidence thresholds on its n-gram statistics; here the policy
// learns both sides online and compares expected committed tokens per millisecond:
//
//   MTP     E = the mean tokens a window of that size has committed (EMA), at the measured cost of that size
//   lookup  E(k) = 1 + q + q^2 + ... + q^k for k <= the proposal, q = the acceptance rate of lookup drafts whose
//           match was about as long (4 buckets of match length, decayed counts), at the measured cost of k + 1
//
// and takes the lookup window only when its best E/cost beats the MTP's by `margin`. Costs are the measured round
// times per window size (EMA; sizes not seen yet are scaled from seen ones by a prior shape), so the policy adapts
// to the machine and the context length. A proposal it declines is still scored against the tokens the round
// committed, so a bucket's rate keeps learning while its windows are not taken. It only chooses which drafts to
// verify: the output is unchanged.
#pragma once

#include <array>
#include <cstdint>

namespace qwada::spec {

class DraftPolicy {
public:
    static constexpr int kMaxT = 8;
    static constexpr int kBuckets = 4;

    explicit DraftPolicy(int max_t, double margin = 0.03);

    struct Pick {
        bool lookup = false;
        int t = 1;                      // window size (1 + drafts)
    };
    /// `t_mtp`: the MTP's window; `lookup_k`: the lookup proposal's length (0 = none); `match`: its match length.
    Pick choose(int t_mtp, int lookup_k, int match) const;
    /// After the round: the window it used, the drafts accepted, and the round's time (verify + commit + draft).
    void observe(bool lookup, int t, int accepted, int match, double round_ms);
    /// After a round that declined a lookup proposal (`k` drafts, `match`): the `n` tokens it committed show how
    /// many of those drafts verify would have accepted, up to `n`.
    void observe_declined(const int32_t* proposal, int k, const int32_t* committed, int n, int match);
    /// A new request's text: the lookup rates start again from their priors; the round costs and the MTP's outcomes
    /// stay.
    void new_request();

    double lookup_rate(int match) const;   // current q for a match length
    double cost_ms(int t) const;           // measured or scaled round time of a window of t tokens
    /// What one more window token adds to a round: the slope of the measured round times over window size (a fit
    /// weighted by how often each size was seen), or 0 while fewer than two sizes are measured.
    double token_cost_ms() const;
    /// Committed tokens per millisecond over recent rounds, or 0 before the first.
    double tokens_per_ms() const { return round_ms_ > 0 ? round_tok_ / round_ms_ : 0.0; }

private:
    static int bucket(int match);
    double mtp_tokens(int t) const;
    void count_lookup(int match, int accepted, bool cut);

    int max_t_;
    double margin_;
    std::array<double, kMaxT + 1> cost_{}, cost_n_{};      // round ms by window size
    std::array<double, kMaxT + 1> mtp_tok_{}, mtp_n_{};    // tokens committed by MTP windows of that size
    std::array<double, kBuckets> ok_{}, bad_{};            // lookup drafts accepted / windows cut short, decayed
    double round_tok_ = 0.0, round_ms_ = 0.0;              // committed tokens and ms per round (EMAs)
};

}  // namespace qwada::spec
