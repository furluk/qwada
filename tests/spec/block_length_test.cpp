// tests/spec/block_length_test.cpp - BlockLength: how many of a block drafter's proposals a window verifies.
//
// With measured round costs (DraftPolicy) the rule checks that
//   1. without a usable cost estimate, drafts are kept while their joint chance stays at or above 0.3;
//   2. DraftPolicy's token cost is the slope of the round times and its rate is committed tokens over round time;
//   3. a draft is kept while its joint chance is worth one more window token, and dropped where it is not;
//   4. a confidence bin whose drafts keep failing stops being verified, and one whose drafts keep holding is;
//   5. a window whose drafts all held counts its first left-out draft by the next token;
//   6. an MTP head's first draft learns apart from the block's drafts;
//   7. a slow wide window cannot suppress sure drafts, and old timings expire.
#include "qwada/spec/block_length.hpp"
#include "qwada/spec/draft_policy.hpp"

#include <cmath>
#include <cstdio>

using qwada::spec::BlockLength;
using qwada::spec::DraftPolicy;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
double cost(int t, double token = 2.0) { return 20.0 + token * (t - 1); }   // ms per round
// Rounds of every window size, 3 drafts accepted each, at `token` ms per window token.
void measure(DraftPolicy& p, double token) {
    for (int t = 2; t <= 8; ++t)
        for (int i = 0; i < 40; ++i) p.observe(false, t, 3, 0, cost(t, token));
}
}  // namespace

int main() {
    std::printf("block_length_test\n");
    const float sure[7] = {0.999f, 0.999f, 0.999f, 0.999f, 0.999f, 0.999f, 0.999f};
    {
        BlockLength b;
        DraftPolicy p(8);
        check(b.choose(sure, 7, p) == 7, "unmeasured costs: sure drafts all verified");
        const float mixed[7] = {0.85f, 0.6f, 0.4f, 0.999f, 0.999f, 0.999f, 0.999f};   // 0.77, 0.5, 0.32 by prior
        check(b.choose(mixed, 7, p) == 2, "unmeasured costs: stop where the chance falls below 0.3");
        check(b.choose(sure, 0, p) == 0, "nothing proposed: nothing verified");
    }
    {
        DraftPolicy p(8);
        for (int i = 0; i < 40; ++i) {
            p.observe(false, 4, 3, 0, cost(4));
            p.observe(false, 6, 3, 0, cost(6));
        }
        check(std::fabs(p.token_cost_ms() - 2.0) < 1e-9, "token cost: the slope of the round times");
        const double rate = 4.0 / ((cost(4) + cost(6)) / 2.0);
        check(std::fabs(p.tokens_per_ms() - rate) < 0.01 * rate, "rate: committed tokens over round time");
    }
    {
        // chances by prior: 0.77, 0.385, 0.19, then about the same
        const float mixed[7] = {0.85f, 0.6f, 0.6f, 0.999f, 0.999f, 0.999f, 0.999f};
        BlockLength b;
        DraftPolicy cheap(8), dear(8);
        measure(cheap, 1.0);   // needs 4 / 27 * 1 ~ 0.15
        measure(dear, 8.0);    // needs 4 / 76 * 8 ~ 0.42
        check(b.choose(mixed, 7, DraftPolicy(8)) == 2, "unmeasured costs: two of the mixed drafts");
        check(b.choose(mixed, 7, cheap) == 7, "cheap window tokens: all of them");
        check(b.choose(mixed, 7, dear) == 1, "dear window tokens: one");
    }
    {
        DraftPolicy p(8);
        BlockLength b;
        const float c[7] = {0.999f, 0.999f, 0.92f, 0.999f, 0.999f, 0.999f, 0.999f};
        check(b.choose(c, 7, p) == 7, "a 0.92 draft starts verified");
        for (int i = 0; i < 200; ++i) b.observe(c, 7, 7, 2, false);   // the third draft always fails
        check(b.rate(0.92f) < 0.15, "failing bin: its rate falls below 0.15");
        check(b.choose(c, 7, p) == 2, "failing bin: no longer verified");
        const float d[7] = {0.999f, 0.999f, 0.2f, 0.999f, 0.999f, 0.999f, 0.999f};
        check(b.choose(d, 7, p) == 2, "a 0.2 draft starts declined after two sure ones");
        for (int i = 0; i < 200; ++i) b.observe(d, 7, 2, 2, true);   // declined, but the next token matches
        check(b.rate(0.2f) > 0.85, "declined bin: learns from the next token");
        check(b.choose(d, 7, p) == 7, "declined bin: verified again");
    }
    {
        DraftPolicy p(8);
        BlockLength b;
        const float c[3] = {0.2f, 0.999f, 0.999f};
        for (int i = 0; i < 200; ++i) b.observe(c, 3, 3, 3, false, true);   // the head's 0.2 drafts all hold
        check(b.rate(0.2f, true) > 0.9 && std::fabs(b.rate(0.2f) - 0.16) < 1e-9, "head draft: learned apart");
        check(b.choose(c, 3, p, true) == 3, "head draft: its own rate decides");
        check(b.choose(c, 3, p) == 0, "block draft of the same confidence: the block's rate");
    }
    {
        BlockLength b;
        DraftPolicy p(8);
        for (int i = 0; i < 40; ++i) p.observe(false, 1, 0, 0, 5.0);
        p.observe(false, 2, 1, 0, 7.0);
        check(p.token_cost_ms() == 0.0, "one adjacent width gives too little variation");
        p.observe(false, 8, 7, 0, 75.0);
        check(p.token_cost_ms() * p.tokens_per_ms() > 1.0, "slow wide window: unconstrained threshold exceeds one");
        check(b.choose(sure, 7, p) == 7, "slow wide window: sure drafts still verified");
        const float mixed[] = {0.85f, 0.6f};
        check(b.choose(mixed, 2, p, true) == 1, "head and block: only the likely prefix survives the cap");
        p.new_request();
        for (int i = 0; i < 100; ++i) p.observe(false, 1, 0, 0, 5.0);
        check(p.token_cost_ms() == 0.0 && b.choose(mixed, 2, p) == 2, "single width: stale cost expires");
        for (int i = 0; i < 200; ++i) {
            p.observe(false, 1, 0, 0, 5.0);
            p.observe(false, 3, 2, 0, 6.0);
        }
        check(std::fabs(p.token_cost_ms() - 0.5) < 1e-6, "recent costs replace the slow wide window");
    }
    std::printf(g_fail == 0 ? "PASS\n" : "FAIL (%d)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
