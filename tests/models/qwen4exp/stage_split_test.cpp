// tests/models/qwen4exp/stage_split_test.cpp - how many of a layer's CPU misses go over PCIe.
#include "qwada/models/qwen4exp/decode/stage_split.hpp"

#include <cstdio>

using qwada::core::StageRates;
using qwada::core::stage_counts;
using qwada::core::stage_rate_step;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    constexpr int64_t kBlob = 2380800;
    constexpr int kCap = 80, kSlots = 15;
    const auto none = [](const std::vector<int32_t>& k) {
        for (int32_t v : k) if (v != 0) return false;
        return true;
    };
    // nothing measured, or host memory that serves either side alone: the CPU keeps every miss
    CHECK(none(stage_counts(kBlob, {}, kCap, kSlots)));
    CHECK(none(stage_counts(kBlob, {33e3, 23e3, 14e3}, kCap, kSlots)));
    CHECK(none(stage_counts(kBlob, {60e3, 60e3, 1e3}, kCap, kSlots)));
    // a slow pool beside a link that hardly slows it: shares that grow with the misses while there are slots for them
    const auto k = stage_counts(kBlob, {12e3, 11e3, 20e3}, kCap, kSlots);
    CHECK((int) k.size() == kCap + 1 && k[0] == 0 && k[8] >= 4 && k[8] < 8);
    for (int m = 1; m <= kCap; ++m) CHECK(k[(size_t) m] <= m && k[(size_t) m] <= kSlots);
    for (int m = 1; m <= 24; ++m) CHECK(k[(size_t) m] >= k[(size_t) m - 1]);
    // a small difference between two measurements is none
    CHECK(stage_rate_step(20.5e3) == stage_rate_step(21.5e3));
    CHECK(stage_rate_step(0.0) == 0.0);
    std::printf(fails ? "stage_split_test: FAILED\n" : "stage_split_test: ok\n");
    return fails ? 1 : 0;
}
