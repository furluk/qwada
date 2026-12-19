// include/qwada/program/pcie_balance.hpp - the PCIe share, refined from what the CPU pool actually costs.
//
// A decode window's missed experts are split: the GPU reads a share of them over the link and computes them on its
// SMs, the CPU pool computes the rest.  The startup probe prices the link alone, which is only half the question:
// when the pool is fast the GPU's copy adds nothing, and when it is slow the copy is what saves the window.  This
// fits the pool's real cost per expert from the windows that have already run and recomputes the share from it.
#pragma once

#include "qwada/kernels/cpu/native_expert.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace qwada::program {

/// Pool cost factor used to choose the GPU share of missed experts.
inline double pcie_pool_factor(double pool_gbps) {
    if (pool_gbps >= 30.0) return 1.85;
    if (pool_gbps <= 12.0) return 0.8;
    return 0.8 + (pool_gbps - 12.0) * (1.05 / 18.0);
}

/// PCIe share rounded to 0.05 and bounded for the auto-balancer.
inline double pcie_share_for(double link_gbps, double pool_gbps) {
    const double raw = link_gbps / (link_gbps + pcie_pool_factor(pool_gbps) * pool_gbps);
    return std::min(0.95, std::max(0.10, std::round(raw * 20.0) / 20.0));
}

// Compare live cache capacity with the last fit, not the preceding window.
// Small KV allocations accumulate. A fully resident cache needs no timer.
struct PcieRefit {
    enum class Action { keep, suspend, restart };
    bool enabled = false;
    int64_t anchor = -1;

    Action observe(int64_t slots, int64_t total) {
        if (slots >= total) {
            if (anchor < 0) return Action::keep;
            anchor = -1;
            return Action::suspend;
        }
        const int64_t step = (total + 15) / 16;
        if (anchor >= 0 && std::abs(slots - anchor) < step) return Action::keep;
        anchor = slots;
        return Action::restart;
    }
};

struct PcieBalance {
    bool on = false;
    double link_gbps = 0.0, blob_bytes = 0.0;
    double acc_ms = 0.0;
    int64_t acc_jobs = 0;
    int windows = 0, acc_batches = 0, updates = 0;

    /// One window. Each nonempty layer contributes a batch of distinct CPU experts.
    /// Return the new share or -1 to keep the current one.
    double window(double ms_run, int64_t jobs, double cur, double* tc_us, double* rate, int batches = 1) {
        if (!on) return -1.0;
        ++windows;
        if (batches > 0 && jobs > 0 && ms_run > 0.0) {
            acc_ms += ms_run;
            acc_jobs += jobs;
            acc_batches += batches;
        }
        // Empty windows count toward the timeout, but never toward the pool rate.
        if (acc_batches < (updates == 0 ? 48 : 96) || acc_jobs < 300) {
            if (windows >= 2000) on = false;
            return -1.0;
        }
        windows = 0;
        const double tc = acc_ms * 1000.0 / (double) acc_jobs;   // microseconds an expert on the pool
        acc_ms = 0.0;
        acc_jobs = 0;
        acc_batches = 0;
        if (++updates >= 3) on = false;                          // three fits, then it stops
        if (!(tc > 1.0) || !(blob_bytes > 0.0) || !(link_gbps > 0.0)) return -1.0;
        const double r = blob_bytes / (tc * 1e-6) / 1e9;         // the pool's bytes a second
        const double f = pcie_share_for(link_gbps, r);
        *tc_us = tc;
        *rate = r;
        return std::fabs(f - cur) < 0.025 ? -1.0 : f;
    }
};

// Pool only the first estimate. The independent layer fits keep all their samples.
struct PcieGroup {
    std::vector<size_t> layers;
    PcieBalance fit;

    template <class Layer>
    double seed(const std::vector<Layer>& samples, double cur) {
        double ms = 0.0;
        int64_t jobs = 0;
        int batches = 0;
        for (size_t l : layers) {
            const auto& sample = samples[l];
            if (sample.jobs <= 0 || !(sample.ms > 0.0)) continue;
            ms += sample.ms;
            jobs += sample.jobs;
            ++batches;
        }
        double tc = 0.0, rate = 0.0;
        const double share = fit.window(ms, jobs, cur, &tc, &rate, batches);
        if (fit.updates) fit.on = false;
        return share;
    }
};

inline std::vector<PcieGroup> pcie_groups(const std::vector<qwada::kernels::cpu::NativeFmt>& formats, double link_gbps) {
    std::vector<PcieGroup> groups;
    for (size_t l = 0; l < formats.size(); ++l) {
        const auto& f = formats[l];
        auto it = std::find_if(groups.begin(), groups.end(), [&](const PcieGroup& group) {
            const auto& g = formats[group.layers.front()];
            return f.gu_type == g.gu_type && f.up_type == g.up_type && f.d_type == g.d_type &&
                   f.n_embd == g.n_embd && f.n_ff == g.n_ff && f.swiglu_limit == g.swiglu_limit && f.bytes == g.bytes;
        });
        if (it == groups.end()) {
            auto& group = groups.emplace_back();
            group.layers.push_back(l);
            group.fit.link_gbps = link_gbps;
            group.fit.blob_bytes = (double) f.bytes;
        } else {
            it->layers.push_back(l);
            it->fit.on = true;
        }
    }
    return groups;
}

}  // namespace qwada::program
