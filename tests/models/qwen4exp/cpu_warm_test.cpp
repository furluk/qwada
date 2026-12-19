#include "../../../src/models/qwen4exp/decode/verify/cpu_warm.hpp"
#include "qwada/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using qwada::core::CpuWarm;
using qwada::core::verify_detail::warm_logits;

// The scalar reference preserves the pairings of the original two signed word dot products.
float reference(const CpuWarm& c, int t, int e, const std::vector<float>& scales) {
    const int blocks = c.n_embd / 32;
    float sums[8]{};
    for (int b = 0; b < blocks; ++b) {
        const int i = (c.layer * c.n_expert + e) * blocks + b;
        const auto* w = c.rq.data() + i * 16;
        const auto* x = reinterpret_cast<const int8_t*>(c.xq + (t * blocks + b) * 36 + 4);
        const float scale = scales[t * blocks + b] * c.rs[i];
        for (int lane = 0; lane < 8; ++lane) {
            int dot = 0;
            for (int j : {2 * lane, 2 * lane + 1}) {
                dot += ((w[j] & 15) - 8) * x[j];
                dot += ((w[j] >> 4) - 8) * x[j + 16];
            }
            sums[lane] = std::fma(float(dot), scale, sums[lane]);
        }
    }
    for (int half : {4, 2, 1})
        for (int i = 0; i < half; ++i) sums[i] += sums[i + half];
    return sums[0];
}

bool check_ranking() {
    using namespace qwada::core::verify_detail;
    CpuWarm c{};
    constexpr int n = 7;
    c.n_expert = n;
    c.n_tok = 2;
    c.k = 4;
    c.layer = 1;
    c.max_blobs = 3;
    c.bias.assign(2 * n, 0.0f);
    int32_t main[n] = {0, -1, -1, -1, -1, -1, -1};
    int32_t peer[n] = {-1, 0, -1, -1, -1, -1, -1};
    c.res0 = main;
    c.res1 = peer;
    // Expert 2 is above the cutoff twice. Expert 3 clears it by more once.
    c.logits = {10, 9, 8, 7, 0, 0, 0,
                11, 0, 8, 8.125f, 7, 0, 0};
    int best[CpuWarm::kMaxBlobs]{};
    warm_window(c, 10, 2);
    if (warm_rank(c, best) != 3 || best[0] != 3 || best[1] != 2 || best[2] != 4) return false;
    const int32_t ids[] = {2, 2, 5, 3, 0, -1};
    const int32_t kind[] = {-1, -1, -1, 2, 0, -1};
    warm_observe(c, ids, kind, 6);
    if (c.bias[n + 2] != 0.125f || c.bias[n + 3] != -0.125f || c.bias[n + 5] != 0.25f) return false;
    const auto before = c.bias;
    warm_observe(c, ids, kind, 6);  // a cancelled job has no ranking
    if (c.bias != before) return false;
    warm_window(c, 11, 2);
    if (warm_rank(c, best) != 3 || best[0] != 2 || best[1] != 3 || best[2] != 4) return false;
    for (int i = 0; i < 64; ++i) {
        warm_observe(c, ids, kind, 6);
        if (warm_rank(c, best) != 3 || best[2] != 4) return false;
    }
    if (c.bias[n + 2] != 1 || c.bias[n + 4] != -1 || c.bias[2] != 0) return false;
    warm_window(c, 100, 2);
    if (c.bias != std::vector<float>(2 * n, 0.0f)) return false;
    c.bias[n + 2] = 1;
    warm_window(c, 2, 1);
    if (c.bias[n + 2] != 0) return false;
    std::fill_n(main, n, 1);
    return warm_rank(c, best) == 0;
}

bool check_host_input() {
    using qwada::core::verify_detail::warm_host_input;
    CpuWarm c{};
    c.n_embd = 32;
    c.n_expert = 4;
    c.k = 2;
    c.bias.resize(12);
    c.host_xq.resize(2 * 36);
    qwada::core::GpuPlanSink plan{};
    int32_t counts[] = {2, 4, 0}, dst[] = {0, 2, 1, 3};
    plan.counts = counts;
    plan.dst = dst;
    const int32_t ids[] = {0, 1, 0, 2};
    int32_t res[] = {0, 1, 2, 3, 0, -1, -1, 1, 0, -1, 2, -1};
    // A fully resident layer never published x. The last layer has no successor.
    if (warm_host_input(c, plan, ids, nullptr, 2, 0, res, 3) ||
        warm_host_input(c, plan, ids, nullptr, 2, 2, res, 3)) return false;
    float x[64]{};
    x[0] = 1;
    x[63] = -2;
    counts[1] = 3;
    counts[2] = 1;
    c.layer = 1;
    c.scored = true;
    if (!warm_host_input(c, plan, ids, x, 2, 1, res, 3)) return false;
    if (c.scored || c.bias[5] != 0 || c.bias[6] != 0.25f || c.layer != 2 || c.res0 != res + 8) return false;
    x[0] = x[63] = 0;
    if (c.n_tok != 2 || c.xq != c.host_xq.data() || c.xq[4] != 127 || c.xq[71] != 129) return false;
    // A GPU-only plan can still include a PCIe miss.
    counts[1] = 4;
    counts[2] = 2;
    return warm_host_input(c, plan, ids, x, 2, 1, res, 3) && c.xq[4] == 0 && c.xq[71] == 0;
}

bool check(int width, int experts) {
    std::mt19937 rng(435);
    CpuWarm c{};
    c.layer = 1;
    c.n_embd = width;
    c.n_expert = experts;
    const int blocks = width / 32;
    c.rq.resize(2 * experts * blocks * 16);
    c.rs.resize(2 * experts * blocks);
    for (auto& w : c.rq) w = uint8_t(rng());
    for (auto& s : c.rs) s = (1 + rng() % 997) * 1.e-6f;
    std::vector<uint8_t> x(8 * blocks * 36);
    std::vector<float> scales(8 * blocks);
    for (int i = 0; i < 8 * blocks; ++i) {
        const int exponent = int(rng() % 12) - 11;
        const uint16_t bits = uint16_t((exponent + 15) << 10);
        scales[i] = std::ldexp(1.f, exponent);
        std::memcpy(x.data() + 36 * i, &bits, 2);
        for (int j = 4; j < 36; ++j) x[i * 36 + j] = uint8_t(rng());
        x[i * 36 + 4] = 128;  // signed -128
    }
    c.xq = x.data();
    std::atomic<bool> stop{false};
    for (int nt = 1; nt <= 8; ++nt) {
        c.n_tok = nt;
        c.logits.assign(8 * experts, -999.f);
        stop.store(true);
        warm_logits(c, 0, experts, stop);
        if (!std::all_of(c.logits.begin(), c.logits.end(), [](float v) { return v == -999.f; })) return false;
        stop.store(false);
        for (int e = 0; e < experts; e += 31) warm_logits(c, e, std::min(e + 31, experts), stop);
        for (int t = 0; t < 8; ++t) for (int e = 0; e < experts; ++e) {
            const float expected = t < nt ? reference(c, t, e, scales) : -999.f;
            if (c.logits[t * experts + e] != expected) {
                std::printf("Mismatch width %d nt %d row %d expert %d\n", width, nt, t, e);
                return false;
            }
        }
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        for (int i = 0; i < 32; ++i) warm_logits(c, 0, experts, stop);
        const double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / 32;
        std::printf("warm_logits width %d nt %d experts %d, %.2f us\n", width, nt, experts, us);
    }
    return true;
}
}  // namespace

int main() {
    if (!check_ranking()) { std::puts("CPU expert ranking failed"); return 1; }
    if (!qwada::kernels::cpu::cpu_avx2_ok()) return 77;
    if (!check_host_input()) { std::puts("CPU host doorbell input failed"); return 1; }
    return check(2048, 256) && check(2560, 512) ? 0 : 1;
}
