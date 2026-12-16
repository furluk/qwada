// tests/program/pcie_balance_test.cpp - pool-rate share rule and decode-window fitting.
#include "qwada/program/pcie_balance.hpp"

#include <cmath>
#include <cstdio>

using namespace qwada::program;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)
static bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

int main() {
    CHECK(near(pcie_pool_factor(0.0), 0.8));
    CHECK(near(pcie_pool_factor(12.0), 0.8));
    CHECK(near(pcie_pool_factor(21.0), 1.325));
    CHECK(near(pcie_pool_factor(30.0), 1.85));
    CHECK(near(pcie_pool_factor(65.0), 1.85));

    CHECK(near(pcie_share_for(56.1, 61.2), 0.35));
    CHECK(near(pcie_share_for(56.3, 10.3), 0.85));
    CHECK(near(pcie_share_for(50.0, 1.0), 0.95));
    CHECK(near(pcie_share_for(1.0, 100.0), 0.10));
    for (double r = 1.0; r <= 100.0; r += 1.0) {
        const double share = pcie_share_for(50.0, r);
        CHECK(share >= 0.10 && share <= 0.95);
        CHECK(near(std::round(share * 20.0) / 20.0, share));
    }

    PcieBalance b;
    b.on = true;
    b.link_gbps = 30.0;
    b.blob_bytes = 1.0e6;
    double tc_us = 0.0, rate = 0.0;
    for (int w = 1; w <= 48; ++w) {
        const double share = b.window(1.0, 10, 0.6, &tc_us, &rate);
        if (w < 48) CHECK(share < 0.0);
        else CHECK(near(share, 0.8));
    }
    CHECK(b.updates == 1 && b.acc_win == 0);
    CHECK(near(tc_us, 100.0));
    CHECK(near(rate, 10.0));

    // No jobs means no pool sample. A shared expert counts once even if it serves several tokens.
    CHECK(b.window(1.0, 0, 0.8, &tc_us, &rate) < 0.0);
    CHECK(b.window(0.0, 3, 0.8, &tc_us, &rate) < 0.0);
    CHECK(b.acc_win == 0 && b.acc_ms == 0.0 && b.acc_jobs == 0);
    for (int w = 0; w < 100; ++w) {
        const int jobs = (w % 2 == 0) ? 1 : 5;
        const double share = b.window(jobs * 0.05, jobs, 0.8, &tc_us, &rate);
        if (w < 99) CHECK(share < 0.0);
        else CHECK(near(share, pcie_share_for(30.0, 20.0)));
    }
    CHECK(b.updates == 2 && near(tc_us, 50.0) && near(rate, 20.0));

    PcieBalance idle;
    idle.on = true;
    for (int i = 0; i < 1999; ++i) CHECK(idle.window(0.0, 0, 0.6, &tc_us, &rate) < 0.0);
    CHECK(idle.on && idle.acc_win == 0);
    CHECK(idle.window(0.0, 0, 0.6, &tc_us, &rate) < 0.0 && !idle.on);

    PcieBalance off;
    CHECK(off.window(1.0, 10, 0.6, &tc_us, &rate) < 0.0);
    CHECK(off.acc_win == 0 && off.acc_jobs == 0);

    std::printf(fails ? "pcie_balance_test: FAILED\n" : "pcie_balance_test: ok\n");
    return fails ? 1 : 0;
}
