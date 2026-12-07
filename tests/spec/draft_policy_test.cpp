// tests/spec/draft_policy_test.cpp - DraftPolicy: when does a lookup window beat the MTP's?
//
// Simulated rounds with measured window costs (about 10 ms more per token) check that
//   1. with no lookup proposal the MTP window is kept;
//   2. lookup drafts that are mostly rejected stop being taken (their bucket's rate falls);
//   3. lookup drafts that are always accepted are taken, and the window grows with them;
//   4. match-length buckets learn separately (short matches failing does not stop long ones);
//   5. the policy never proposes a window beyond its cap;
//   6. a declined proposal is scored against the committed tokens: a bucket written off by early misses is taken
//      again once those tokens show its drafts would have held, and agreement up to the end of the committed tokens
//      is not a miss;
//   7. a new request starts the lookup rates again from their priors and keeps the measured costs.
#include "qwada/core/draft_cum.hpp"
#include "qwada/spec/draft_policy.hpp"

#include <cstdio>

using qwada::spec::DraftPolicy;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
double cost(int t) { return 19.0 + 10.5 * (t - 1); }   // ms per round, measured shape
}  // namespace

int main() {
    std::printf("draft_policy_test\n");
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));   // MTP windows of 4: 3 tokens each
        const DraftPolicy::Pick k = p.choose(4, 0, 0);
        check(!k.lookup && k.t == 4, "no proposal: the MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 2, 0, cost(4));
        for (int t = 2; t <= 6; ++t) p.observe(false, t, 0, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 0, 4, cost(6));      // short matches, all rejected
        check(p.lookup_rate(4) < 0.15, "rejected short-match drafts: their rate falls below 0.15");
        check(!p.choose(4, 5, 4).lookup, "rejected short-match drafts: no longer taken");
        for (int i = 0; i < 40; ++i) p.observe(true, 6, 5, 30, cost(6));     // long matches, all accepted
        check(p.lookup_rate(30) > 0.9, "accepted long-match drafts: their rate rises above 0.9");
        const DraftPolicy::Pick k = p.choose(4, 5, 30);
        check(k.lookup && k.t == 6, "accepted long matches: the full lookup window is taken");
        check(!p.choose(4, 5, 4).lookup, "buckets are separate: short matches still not taken");
        check(p.choose(4, 20, 30).t <= 6, "never beyond the window cap");
    }
    {
        DraftPolicy p(8);
        for (int i = 0; i < 50; ++i) p.observe(false, 3, 2, 0, cost(3));      // a very good MTP: 3 of 3 tokens
        for (int t = 2; t <= 8; ++t) p.observe(false, t, t - 1, 0, cost(t));
        for (int i = 0; i < 40; ++i) p.observe(true, 4, 2, 8, cost(4));       // lookup at q ~ 0.67
        check(!p.choose(3, 7, 8).lookup, "a mediocre lookup does not replace a strong MTP window");
    }
    {
        DraftPolicy p(6);
        for (int i = 0; i < 50; ++i) p.observe(false, 4, 3, 0, cost(4));      // a near-perfect MTP, only size 4 seen
        const DraftPolicy::Pick k = p.choose(4, 5, 40);
        check(k.lookup && k.t == 6, "an unmeasured size is probed for a confident lookup");
        for (int i = 0; i < 3; ++i) p.observe(true, 6, 5, 40, 3.0 * cost(6));   // it turns out very expensive
        check(!p.choose(4, 5, 40).lookup, "after the probes, the measured cost decides");
    }
    {
        DraftPolicy p(8);
        for (int i = 0; i < 50; ++i) p.observe(false, 3, 1, 0, cost(3));      // MTP windows of 3: 2 tokens each
        for (int t = 2; t <= 8; ++t) p.observe(false, t, 1, 0, cost(t));
        for (int i = 0; i < 6; ++i) p.observe(true, 8, 0, 4, cost(8));       // early short-match misses
        check(!p.choose(3, 7, 4).lookup, "early misses: short-match proposals declined");
        const int32_t prop[7] = {5, 6, 7, 8, 9, 10, 11};
        const int32_t same[3] = {5, 6, 7}, off[3] = {4, 6, 7};
        const double q0 = p.lookup_rate(4);
        p.observe_declined(prop, 7, off, 3, 4);
        check(p.lookup_rate(4) < q0, "a declined proposal the committed tokens contradict: a miss");
        for (int i = 0; i < 60; ++i) p.observe_declined(prop, 7, same, 3, 4);
        check(p.lookup_rate(4) > 0.9, "declined proposals the committed tokens confirm: the rate recovers");
        check(p.choose(3, 7, 4).lookup, "the recovered bucket's proposals are taken again");
        const double c8 = p.cost_ms(8);
        p.new_request();
        check(p.lookup_rate(4) == 0.75 && p.cost_ms(8) == c8, "a new request: rates from the priors, costs kept");
    }
    {
        qwada::core::BlockDraftPolicy p;
        check(p.next(0, 0, 4) == 4, "the first window drafts the full width");
        check(p.next(4, 4, 4) == 4, "every draft landed: still capped by the request's width");
        check(p.next(3, 3, 5) == 4, "every draft landed: one row wider");
        check(p.next(4, 2, 5) == 3, "two of four landed: one row past the second");
        check(p.next(3, 0, 5) == 2, "a rejection narrows the window to two drafts");
        check(p.next(2, 0, 5) == 2, "a second rejection keeps the short window");
        check(p.next(2, 4, 5, true) == 2, "a lookup win preserves the draft width");
        check(p.next(2, 0, 5) == 1, "a third rejection probes with one draft");
        check(p.next(1, 0, 5) == 1, "a fourth rejection still probes with one draft");
        check(p.next(1, 0, 5) == 0, "five consecutive rejections pause drafting");
        check(p.next(0, 0, 5) == 1, "drafting resumes after one plain decode window");
        check(p.next(1, 0, 5) == 0, "a failed recovery probe pauses drafting again");
        check(p.next(0, 0, 5) == 1, "another plain decode window is followed by a probe");
        check(p.next(1, 1, 5) == 2, "a successful probe grows the window");
        check(p.next(2, 0, 5) == 2, "a successful probe cleared the rejection streak");
        check(p.next(4, 2, 1, true) == 1, "lookup respects the remaining verification room");
    }
    {
        qwada::core::BlockDraftPolicy p;
        int width = p.next(0, 0, 5);
        for (int i = 0; i < 5; ++i) {
            width = p.next(width, 0, 5);
            width = p.next(width, width, 5);
        }
        check(width == 3 && p.next(width, width, 5) == 3, "isolated misses cap the window before a streak forms");
        for (int i = 0; i < 16; ++i) width = p.next(width, width, 5);
        check(width == 5, "wide windows recover as sustained acceptance ages out the misses");
        check(p.next(5, 5, 1) == 1, "the remaining room caps a fully accepted window");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
