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

    // No timer while resident, even across a long conversation. The first
    // eviction arms fitting, and later small changes accumulate in either direction.
    using Action = PcieRefit::Action;
    PcieRefit refit;
    for (int i = 0; i < 2100; ++i) CHECK(refit.observe(10240, 10240) == Action::keep);
    CHECK(refit.observe(10073, 10240) == Action::restart);
    CHECK(refit.observe(10018, 10240) == Action::keep);
    for (int i = 0; i < 2100; ++i) CHECK(refit.observe(10018, 10240) == Action::keep);
    CHECK(refit.observe(9434, 10240) == Action::keep);
    CHECK(refit.observe(9433, 10240) == Action::restart);
    CHECK(refit.observe(8145, 10240) == Action::restart);
    CHECK(refit.observe(8784, 10240) == Action::keep);
    CHECK(refit.observe(8785, 10240) == Action::restart);
    CHECK(refit.observe(10240, 10240) == Action::suspend);
    CHECK(refit.observe(10240, 10240) == Action::keep);
    CHECK(refit.observe(10239, 10240) == Action::restart);
    CHECK(refit.observe(10240, 10240) == Action::suspend);
    CHECK(refit.observe(0, 17) == Action::restart);
    CHECK(refit.observe(1, 17) == Action::keep);
    CHECK(refit.observe(2, 17) == Action::restart);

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
    CHECK(b.updates == 1 && b.acc_batches == 0);
    CHECK(near(tc_us, 100.0));
    CHECK(near(rate, 10.0));

    // No jobs means no pool sample. A shared expert counts once even if it serves several tokens.
    CHECK(b.window(1.0, 0, 0.8, &tc_us, &rate) < 0.0);
    CHECK(b.window(0.0, 3, 0.8, &tc_us, &rate) < 0.0);
    CHECK(b.acc_batches == 0 && b.acc_ms == 0.0 && b.acc_jobs == 0);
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
    CHECK(idle.on && idle.acc_batches == 0);
    CHECK(idle.window(0.0, 0, 0.6, &tc_us, &rate) < 0.0 && !idle.on);

    // Equal byte sizes alone do not imply equal CPU cost. Group nonadjacent like formats only.
    qwada::kernels::cpu::NativeFmt fmt;
    fmt.gu_type = fmt.up_type = 23;
    fmt.d_type = 12;
    fmt.n_embd = 2048;
    fmt.n_ff = 512;
    fmt.bytes = 1000000;
    std::vector<qwada::kernels::cpu::NativeFmt> formats(8, fmt);
    formats[1].up_type = 18;
    formats[2].gu_type = 18;
    formats[3].d_type = 20;
    formats[4].n_ff = 640;
    formats[5].swiglu_limit = 7.0f;
    formats[6].bytes += 16;
    auto groups = pcie_groups(formats, 30.0);
    CHECK(groups.size() == 7);
    auto& group = groups.front();
    CHECK(group.layers == std::vector<size_t>({0, 7}));
    for (size_t i = 1; i < groups.size(); ++i) CHECK(!groups[i].fit.on);
    struct Sample { int jobs; double ms; };
    std::vector<Sample> samples(8, {100, 1.0});
    samples[0] = {0, 1.0};
    samples[7] = {0, 0.0};
    CHECK(group.seed(samples, 0.55) < 0.0);
    CHECK(group.fit.acc_batches == 0 && group.fit.acc_jobs == 0);
    // 48 batches in 24 windows. Weight by jobs, not by the two layers' individual rates.
    samples[0] = {2, 0.4};
    samples[7] = {12, 1.0};
    for (int w = 0; w < 23; ++w) CHECK(group.seed(samples, 0.55) < 0.0);
    CHECK(near(group.seed(samples, 0.55), 0.8));
    CHECK(!group.fit.on && group.fit.updates == 1);
    CHECK(group.seed(samples, 0.55) < 0.0);

    // Many active layers must still supply enough distinct jobs. An unchanged estimate also ends pooling.
    auto dense = pcie_groups(std::vector<qwada::kernels::cpu::NativeFmt>(40, fmt), 30.0);
    samples.assign(40, {1, 0.1});
    for (int w = 0; w < 7; ++w) CHECK(dense.front().seed(samples, 0.8) < 0.0);
    CHECK(dense.front().fit.on && dense.front().fit.acc_jobs == 280);
    CHECK(dense.front().seed(samples, 0.8) < 0.0);
    CHECK(!dense.front().fit.on && dense.front().fit.updates == 1);

    PcieBalance off;
    CHECK(off.window(1.0, 10, 0.6, &tc_us, &rate) < 0.0);
    CHECK(off.acc_batches == 0 && off.acc_jobs == 0);

    std::printf(fails ? "pcie_balance_test: FAILED\n" : "pcie_balance_test: ok\n");
    return fails ? 1 : 0;
}
