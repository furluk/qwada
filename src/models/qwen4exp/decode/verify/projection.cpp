#include "common.hpp"
#include "qwada/models/qwen4exp/decode/verify.hpp"
#include "qwada/kernels/bf16_gemv.hpp"
#include "qwada/models/qwen4exp/kernels/dense_tc.hpp"
#include "qwada/kernels/native_mmvq.hpp"
#include "qwada/kernels/pdl.hpp"
#include <cmath>
#include <mutex>
#include <set>
#include <string>
#include <tuple>

namespace qwada::core::verify_detail {

// one stderr line per distinct fast-path fallback (what, a, b)
void note_fallback(const char* what, int a, int b) {
    static std::mutex mu;
    static std::set<std::tuple<std::string, int, int>> seen;
    std::lock_guard<std::mutex> lk(mu);
    if (seen.insert({what, a, b}).second)
        qwada::log::warn("qwada verify", "fallback: %s (types %d / %d)", what, a, b);
}
// a dense projection of the window: dense_tc where dense_tc_mask has the projection's bit and the type, else
// native_mmvq (either one for every window width, so a column's value never depends on T)
void dense_proj(int bit, int type, const void* w, const void* xq, float* y, int n_in, int n_out, int n, void* s) {
    if (n > kernels::kVerifyMaxT) {
        row_groups(n, [&](int t, int m) {
            dense_proj(bit, type, w, (const uint8_t*) xq + q8_rows(n_in, t), y + (size_t) t * n_out, n_in,
                       n_out, m, s);
        });
        return;
    }
    if ((kernels::dense_tc_mask() & bit) && kernels::dense_tc_supported(type, n_in, n_out, w) &&
        kernels::dense_tc_type_on(type))
        kernels::dense_tc(type, w, xq, y, n_in, n_out, n, s);
    else {
        if (kernels::dense_tc_mask() & bit) note_fallback("dense_tc projection on native_mmvq", bit, type);
        kernels::native_mmvq(type, w, xq, y, n_in, n_out, n, s);
    }
}

void quantize_rows(const float* x, void* xq, int n_in, int n, void* s) {
    row_groups(n, [&](int t, int m) {
        kernels::native_quantize_q8_1(x + (size_t) t * n_in, (uint8_t*) xq + q8_rows(n_in, t), n_in, m, s);
    });
}

void gemv_rows(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int64_t n_in, int64_t n_out, int n, void* s) {
    row_groups(n, [&](int t, int m) {
        kernels::bf16_gemv_fp32_mmvf_multi(x + t * ldx, ldx, w, y + t * ldy, ldy, n_in, n_out, m, s);
    });
}

// Memory bandwidth of a card from its attributes, bytes per second.
double card_bandwidth(int dev) {
    int khz = 0, bits = 0;
    if (cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&bits, cudaDevAttrGlobalMemoryBusWidth, dev) != cudaSuccess) {
        cudaGetLastError();
        return 0.0;
    }
    return 2.0 * khz * 1e3 * bits / 8.0;
}

}  // namespace qwada::core::verify_detail
