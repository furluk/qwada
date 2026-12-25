// src/spec/window_rows.cpp - see include/qwada/spec/window_rows.hpp.
#include "qwada/spec/window_rows.hpp"

#include <algorithm>

namespace qwada::spec {
namespace {

constexpr double kAlpha = 0.05;        // EMA weight of a window in the rate and the linear fit
constexpr double kSizeAlpha = 0.15;    // ... in its own size's time
constexpr double kForget = 0.98;       // per window: the sizes not used fall back to the fit and are tried again
constexpr double kRowShare = 0.07;     // a row's share of the mean window time until the sizes vary enough to fit it
constexpr double kMinVar = 0.5;
constexpr double kStartChance = 0.3;   // the least chance worth a row before any window was timed

}  // namespace

void WindowRows::observe(int rows, int tokens, double ms) {
    if (rows < 1 || rows > kMaxRows || ms <= 0) return;
    if (mean_ms_ <= 0) {
        tokens_ = tokens;
        mean_ms_ = ms;
        mean_rows_ = rows;
    } else {
        const double dr = rows - mean_rows_, dm = ms - mean_ms_;
        cov_ = (1.0 - kAlpha) * (cov_ + kAlpha * dr * dm);
        var_ = (1.0 - kAlpha) * (var_ + kAlpha * dr * dr);
        tokens_ += kAlpha * (tokens - tokens_);
        mean_ms_ += kAlpha * dm;
        mean_rows_ += kAlpha * dr;
    }
    for (double& n : seen_) n *= kForget;
    ms_[rows] += std::max(kSizeAlpha, 1.0 / (seen_[rows] + 1.0)) * (ms - ms_[rows]);
    seen_[rows] += 1.0;
}

double WindowRows::cost_ms(int rows) const {
    const double row = var_ > kMinVar ? std::max(0.0, cov_ / var_) : kRowShare * mean_ms_;
    const double fit = std::max(0.1 * mean_ms_, mean_ms_ + row * (rows - mean_rows_));
    const double n = seen_[rows];
    return (n * ms_[rows] + fit) / (n + 1.0);
}

int WindowRows::choose(int seqs, const float* chance, int n) const {
    n = std::min(n, kMaxRows - seqs);
    int best = 0;
    if (mean_ms_ <= 0) {
        while (best < n && chance[best] >= kStartChance) ++best;
        return best;
    }
    const double rate = tokens_ / mean_ms_, base = cost_ms(seqs);
    double gain = 0.0, top = 0.0;
    for (int k = 1; k <= n; ++k) {
        gain += chance[k - 1];
        const double net = gain - rate * (cost_ms(seqs + k) - base);
        if (net > top) { top = net; best = k; }
    }
    return best;
}

}  // namespace qwada::spec
