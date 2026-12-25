// include/qwada/spec/window_rows.hpp - how many rows a window over several sequences verifies.
//
// Every sequence takes one row; the free rows go to the drafts likeliest to be accepted. Another row is worth its
// draft's chance less the window time it adds times the tokens committed per millisecond. The time is measured by
// window size, because it does not grow evenly: one more row can start another group of rows.
#pragma once

#include <array>

namespace qwada::spec {

class WindowRows {
public:
    static constexpr int kMaxRows = 16;

    /// After a window of `rows` rows that committed `tokens` tokens in `ms` (verify + commit + draft).
    void observe(int rows, int tokens, double ms);
    /// The drafts to verify beside `seqs` rows: `chance[0..n)` in descending order, `seqs + n` <= kMaxRows.
    int choose(int seqs, const float* chance, int n) const;
    /// The time of a window of `rows` rows: the measured one, or the linear fit over the recent windows.
    double cost_ms(int rows) const;

private:
    std::array<double, kMaxRows + 1> ms_{}, seen_{};
    double tokens_ = 0.0, mean_ms_ = 0.0, mean_rows_ = 0.0, var_ = 0.0, cov_ = 0.0;   // EMAs over the windows
};

}  // namespace qwada::spec
