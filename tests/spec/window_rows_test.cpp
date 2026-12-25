// tests/spec/window_rows_test.cpp - WindowRows: the rows of a window over several sequences.
//
// The rule checks that
//   1. before any timing, drafts are kept while their chance stays at or above 0.3;
//   2. with an even price per row, a draft is kept while its chance is worth one more row;
//   3. a step in the window time is taken only when the drafts behind it pay for it together;
//   4. a size timed badly once is tried again after enough windows without it.
#include "qwada/spec/window_rows.hpp"

#include <cstdio>

using qwada::spec::WindowRows;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
// 6 ms, 0.3 ms per row, and `step` ms more past 8 rows
double cost(int rows, double step) { return 6.0 + 0.3 * rows + (rows > 8 ? step : 0.0); }
void measure(WindowRows& w, double step, int rounds = 40) {   // 0.6 tokens per ms
    for (int i = 0; i < rounds; ++i)
        for (int r = 2; r <= 16; ++r) w.observe(r, (int) (0.6 * cost(r, step) + 0.5), cost(r, step));
}
}  // namespace

int main() {
    std::printf("window_rows_test\n");
    const float falling[6] = {0.9f, 0.7f, 0.5f, 0.31f, 0.2f, 0.1f};
    {
        WindowRows w;
        check(w.choose(2, falling, 6) == 4, "untimed: drafts down to a chance of 0.3");
        check(w.choose(2, falling, 0) == 0, "no drafts: no rows");
    }
    {
        WindowRows w;
        measure(w, 0.0);
        check(w.choose(2, falling, 6) == 5, "even price: a chance of 0.2 pays for a row, 0.1 does not");
    }
    {
        WindowRows w;
        measure(w, 2.0);
        const float weak[14] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.5f, 0.4f, 0.3f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
        float sure[14];
        for (float& x : sure) x = 0.95f;
        check(w.choose(2, weak, 14) == 6, "a step: weak drafts stop before it");
        check(w.choose(2, sure, 14) == 14, "a step: sure drafts fill the window past it");
    }
    {
        WindowRows w;
        float sure[14];
        for (float& x : sure) x = 0.95f;
        for (int i = 0; i < 40; ++i)
            for (int r = 4; r <= 8; ++r) w.observe(r, 5, cost(r, 0.0));
        for (int r = 9; r <= 16; ++r) w.observe(r, 5, 80.0);
        check(w.choose(2, sure, 14) == 6, "a slow size is left alone");
        for (int i = 0; i < 600; ++i) w.observe(5 + i % 4, 5, cost(5 + i % 4, 0.0));
        check(w.choose(2, sure, 14) > 6, "and tried again later");
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "all passed\n", g_fail);
    return g_fail != 0;
}
