#pragma once

#include <cstdint>
#include <functional>
#include "qwada/models/qwen4exp/shape.hpp"

namespace qwada::prefill::detail {

inline bool gdn_cutlass_rows(int64_t rows) {
    return rows >= 4095 && rows <= 32768;
}

// Match the full cuBLAS projection's reduction, even when the scan splits it into shorter batches.
inline bool gdn_two_sums(int64_t rows) {
    auto band = [rows](int first, int last, int stride, int width) {
        return rows >= first && rows <= last && (rows - first) % stride < width;
    };
    if (models::qwen4exp::shape_is_flash()) {
        return band(4481, 8704, 2048, 128) || band(4865, 9088, 2048, 128) ||
               band(5313, 11520, 2048, 64) || band(5697, 9856, 2048, 64) ||
               band(10689, 11136, 384, 64) || (rows >= 11859 && rows <= 11904);
    }
    return band(4097, 11392, 512, 128) || (rows >= 11788 && rows <= 11904) ||
           band(12353, 14976, 512, 64);
}

// Leave the gate with cuBLAS where neither fused reduction matches the full projection.
inline bool gdn_gate_rows(int64_t rows) {
    if (!gdn_cutlass_rows(rows)) return false;
    if (models::qwen4exp::shape_is_flash())
        return !(rows >= 4225 && rows <= 4288) && !(rows >= 4865 && rows <= 4959);
    return !(rows >= 4097 && rows <= 4224) && !(rows >= 4353 && rows <= 4416);
}

// The gate has a different output width from QKV and selects its reduction independently.
inline bool gdn_gate_two_sums(int64_t rows) {
    struct Range { int first, last; };
    auto contains = [rows](const auto& ranges) {
        for (const auto& range : ranges) {
            if (rows < range.first) break;
            if (rows <= range.last) return true;
        }
        return false;
    };
    if (models::qwen4exp::shape_is_flash()) {
        if (rows >= 8193 && rows <= 16512) {
            const int offset = (rows - 1) % 2048;
            return offset < 128 || (offset >= 640 && offset < 768) || (offset >= 1344 && offset < 1536);
        }
        constexpr Range ranges[] = {
            {4095, 4224}, {4289, 4352}, {4417, 4480}, {4545, 4608}, {4737, 4864},
            {4960, 5120}, {5185, 5248}, {5441, 5632}, {5697, 5760}, {6145, 6272},
            {6337, 6400}, {6785, 6912}, {7105, 7168}, {7489, 7680},
            {17039, 17040}, {17043, 17152}, {17729, 17920}, {18497, 18560},
            {19137, 19200}, {19777, 19840}, {19905, 19968}, {20545, 20608},
        };
        return contains(ranges);
    }
    if (rows >= 7169 && rows <= 25856 && (rows - 1) % 1024 < 256) return true;
    constexpr Range ranges[] = {
        {4225, 4352}, {4417, 4608}, {4673, 4864}, {5121, 5376}, {5407, 5504},
        {5697, 5760}, {5825, 5888}, {6145, 6400}, {6465, 6528}, {6593, 6656},
        {6849, 6912}, {7617, 7680}, {26689, 26880}, {27713, 27776}, {27841, 27904},
        {28737, 28800}, {28865, 28928}, {29889, 29952},
    };
    return contains(ranges);
}

// QKV projection through convolution and SiLU. Scratch holds three rows per tile and the final history.
bool gdn_cutlass_conv(const uint16_t* input, const uint16_t* weights, float* history, const float* conv_w,
                      float* scratch, float* h, int rows, bool two_sums, void* stream);

// Project the gate and normalize complete heads from the FP32 recurrence output.
bool gdn_cutlass_gate(const uint16_t* input, const uint16_t* weights, const float* y, const float* gamma,
                      float eps, uint16_t* output, int rows, bool two_sums, void* stream);

/// The scan goes by batches of this many rows, the last one of up to twice as many less one: between two of them the state and
/// the history are those before the next row.
constexpr int64_t kGdnBatch = 1024;
/// Called with the launches up to row `row`, a multiple of kGdnBatch at least as many rows before the end, made (0: none).
struct GdnMark {
    int64_t row = 0;
    std::function<void()> reached;
};

// Supply either precomputed z or the gate weights for a supported row count.
bool gdn_cutlass_scan(const uint16_t* input, const uint16_t* weights, float* state, float* history, float* qkv,
                      const float* conv_w, const float* gate, const float* beta, const float* z,
                      const uint16_t* gate_weights, const float* gamma,
                      float eps, float* h, float* y, int64_t rows, void* stream, const GdnMark& mark = {});

}  // namespace qwada::prefill::detail
