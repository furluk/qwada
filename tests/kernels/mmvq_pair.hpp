// tests/kernels/mmvq_pair.hpp - checks and timings of two projections of the same activations in one launch.
#pragma once

#include "qwada/artifact/dequant.hpp"
#include "qwada/kernels/f16_bits.hpp"
#include "qwada/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <vector>

namespace {

using PairLaunch = bool (*)(int type, const void* a, const void* b, const void* x_q8_1, float* y_a, float* y_b,
                            int n_in, int n_out, int ncols, void* stream);

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

struct PairQ81Block {
    uint16_t d;
    uint16_t sum;
    int8_t qs[32];
};
static_assert(sizeof(PairQ81Block) == 36);

uint16_t pair_sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t)(((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

/// The pair `pair` launches against separate, single-column and CPU products of the same matrices.
bool pair_case(PairLaunch pair, int type, int n_in, int n_out, int ncols, cudaStream_t stream, bool repeat = true) {
    namespace k = qwada::kernels;
    const int block_elems = type == 8 ? 32 : 256;
    const int block_bytes = type == 8 ? 34 : 210;
    const int scale_offset = type == 8 ? 0 : 208;
    const std::size_t weight_bytes = k::native_mmvq_weight_bytes(type, n_in, n_out);
    const std::size_t qcol_bytes = k::native_q8_1_bytes(n_in, 1);
    const std::size_t qbytes = k::native_q8_1_bytes(n_in, ncols);
    const std::size_t output_count = std::size_t(ncols) * n_out;
    std::mt19937 rng(0x73a1u + (unsigned)type * 31u + (unsigned)n_out);
    std::vector<uint8_t> wa(weight_bytes), wb(weight_bytes);
    for (uint8_t& value : wa) value = (uint8_t)rng();
    for (uint8_t& value : wb) value = (uint8_t)rng();
    const std::size_t blocks = std::size_t(n_out) * (n_in / block_elems);
    for (std::size_t i = 0; i < blocks; ++i) {
        const uint16_t ha = pair_sane_half(rng), hb = pair_sane_half(rng);
        std::memcpy(wa.data() + i * block_bytes + scale_offset, &ha, sizeof(ha));
        std::memcpy(wb.data() + i * block_bytes + scale_offset, &hb, sizeof(hb));
    }
    std::normal_distribution<float> normal(0.0f, 0.7f);
    std::vector<float> x(std::size_t(ncols) * n_in);
    const bool down = type == 8 && (n_in == 512 || n_in == 640) && n_out == 4 * n_in;
    // Fix the first token and the hash fixture. Vary the other tokens' block scales.
    for (std::size_t i = 0; i < x.size(); ++i)
        x[i] = down && (i < std::size_t(n_in) || ncols == 8)
                   ? (i % 32 == 0 ? 127 : int(rng() % 255) - 127) / 128.f
                   : normal(rng);
    if (repeat && ncols > 1)
        std::copy_n(x.begin(), n_in, x.begin() + std::size_t(ncols - 1) * n_in);

    void *dwa = nullptr, *dwb = nullptr, *dxq = nullptr;
    float* dx = nullptr;
    float *d_base_a = nullptr, *d_base_b = nullptr, *d_pair_a = nullptr, *d_pair_b = nullptr;
    float *d_single_a = nullptr, *d_single_b = nullptr;
    auto alloc = [&](void** pointer, std::size_t bytes, const char* label) {
        return ck(cudaMalloc(pointer, bytes), label);
    };
    const std::size_t output_bytes = (output_count + 2) * sizeof(float);
    bool ok = alloc(&dwa, weight_bytes, "pair weights A") && alloc(&dwb, weight_bytes, "pair weights B") &&
              alloc((void**)&dx, x.size() * sizeof(float), "pair input") && alloc(&dxq, qbytes, "pair Q8_1") &&
              alloc((void**)&d_base_a, output_bytes, "pair baseline A") &&
              alloc((void**)&d_base_b, output_bytes, "pair baseline B") &&
              alloc((void**)&d_pair_a, output_bytes, "pair result A") &&
              alloc((void**)&d_pair_b, output_bytes, "pair result B") &&
              alloc((void**)&d_single_a, output_bytes, "pair single A") &&
              alloc((void**)&d_single_b, output_bytes, "pair single B");
    if (!ok) return false;
    ok = ck(cudaMemcpy(dwa, wa.data(), weight_bytes, cudaMemcpyHostToDevice), "copy pair weights A") &&
         ck(cudaMemcpy(dwb, wb.data(), weight_bytes, cudaMemcpyHostToDevice), "copy pair weights B") &&
         ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "copy pair input") &&
         ck(cudaMemset(d_base_a, 0xa5, output_bytes), "fill pair baseline A") &&
         ck(cudaMemset(d_base_b, 0xa5, output_bytes), "fill pair baseline B") &&
         ck(cudaMemset(d_pair_a, 0xa5, output_bytes), "fill pair output A") &&
         ck(cudaMemset(d_pair_b, 0xa5, output_bytes), "fill pair output B") &&
         ck(cudaMemset(d_single_a, 0xa5, output_bytes), "fill pair single A") &&
         ck(cudaMemset(d_single_b, 0xa5, output_bytes), "fill pair single B");
    if (!ok) return false;
    k::native_quantize_q8_1(dx, dxq, n_in, ncols, stream);
    k::native_mmvq(type, dwa, dxq, d_base_a + 1, n_in, n_out, ncols, stream);
    k::native_mmvq(type, dwb, dxq, d_base_b + 1, n_in, n_out, ncols, stream);
    bool launched = false;
    try {
        launched = pair(type, dwa, dwb, dxq, d_pair_a + 1, d_pair_b + 1,
                        n_in, n_out, ncols, stream);
    } catch (const std::exception& error) {
        std::printf("MMVQ pair type=%d N=%d M=%d T=%d: %s\n", type, n_in, n_out, ncols, error.what());
        return false;
    }
    if (ncols == 1 ? launched : !launched) {
        std::printf("MMVQ pair type=%d N=%d M=%d T=%d: wrong eligibility result\n", type, n_in, n_out, ncols);
        return false;
    }
    for (int token = 0; token < ncols; ++token) {
        const auto* q = static_cast<const uint8_t*>(dxq) + std::size_t(token) * qcol_bytes;
        const std::size_t at = 1 + std::size_t(token) * n_out;
        if (down) {
            // The streamed call keeps the independent four-warp reduction.
            k::native_q8_0_mmvq_stream(dwa, q, d_single_a + at, n_in, n_out, stream);
            k::native_q8_0_mmvq_stream(dwb, q, d_single_b + at, n_in, n_out, stream);
        } else {
            k::native_mmvq(type, dwa, q, d_single_a + at, n_in, n_out, 1, stream);
            k::native_mmvq(type, dwb, q, d_single_b + at, n_in, n_out, 1, stream);
        }
    }
    ok = ck(cudaStreamSynchronize(stream), "pair sync");
    std::vector<uint8_t> host_q(qbytes);
    ok = ok && ck(cudaMemcpy(host_q.data(), dxq, qbytes, cudaMemcpyDeviceToHost), "read pair Q8_1");
    std::vector<float> base_a(output_count + 2), base_b(output_count + 2), pair_a(output_count + 2),
                       pair_b(output_count + 2), single_a(output_count + 2), single_b(output_count + 2);
    ok = ok && ck(cudaMemcpy(base_a.data(), d_base_a, output_bytes, cudaMemcpyDeviceToHost), "read pair baseline A") &&
         ck(cudaMemcpy(base_b.data(), d_base_b, output_bytes, cudaMemcpyDeviceToHost), "read pair baseline B") &&
         ck(cudaMemcpy(pair_a.data(), d_pair_a, output_bytes, cudaMemcpyDeviceToHost), "read pair A") &&
         ck(cudaMemcpy(pair_b.data(), d_pair_b, output_bytes, cudaMemcpyDeviceToHost), "read pair B") &&
         ck(cudaMemcpy(single_a.data(), d_single_a, output_bytes, cudaMemcpyDeviceToHost), "read pair single A") &&
         ck(cudaMemcpy(single_b.data(), d_single_b, output_bytes, cudaMemcpyDeviceToHost), "read pair single B");
    if (!ok) return false;
    const uint32_t guard = 0xa5a5a5a5u;
    bool parity = true;
    double max_abs_cpu = 0.0, max_rel_cpu = 0.0;
    static int frozen_type = 0;
    static int frozen_n_in = 0;
    static int frozen_n_out = 0;
    static std::vector<uint8_t> frozen_q;
    static std::vector<float> frozen_a, frozen_b;
    const bool track_positions = repeat && (down || n_in == 4 * n_out);
    bool same_row_position = true;
    if (track_positions && ncols == 1) {
        frozen_type = type;
        frozen_n_in = n_in;
        frozen_n_out = n_out;
        frozen_q.assign(host_q.begin(), host_q.begin() + qcol_bytes);
        frozen_a.assign(single_a.begin() + 1, single_a.begin() + 1 + n_out);
        frozen_b.assign(single_b.begin() + 1, single_b.begin() + 1 + n_out);
    }
    if (track_positions && ncols > 1) {
        const bool have_frozen = frozen_type == type && frozen_n_in == n_in && frozen_n_out == n_out &&
                                 frozen_q.size() == qcol_bytes && frozen_a.size() == std::size_t(n_out) &&
                                 frozen_b.size() == std::size_t(n_out);
        same_row_position = have_frozen;
        if (have_frozen) {
            const std::size_t last_q = std::size_t(ncols - 1) * qcol_bytes;
            same_row_position = same_row_position &&
                                std::memcmp(host_q.data(), frozen_q.data(), qcol_bytes) == 0 &&
                                std::memcmp(host_q.data() + last_q, frozen_q.data(), qcol_bytes) == 0;
            for (int row = 0; row < n_out; ++row) {
                for (int token : {0, ncols - 1}) {
                    const std::size_t at = std::size_t(token) * n_out + row + 1;
                    same_row_position = same_row_position &&
                                        std::memcmp(&base_a[at], &frozen_a[row], sizeof(float)) == 0 &&
                                        std::memcmp(&base_b[at], &frozen_b[row], sizeof(float)) == 0 &&
                                        std::memcmp(&single_a[at], &frozen_a[row], sizeof(float)) == 0 &&
                                        std::memcmp(&single_b[at], &frozen_b[row], sizeof(float)) == 0 &&
                                        std::memcmp(&pair_a[at], &frozen_a[row], sizeof(float)) == 0 &&
                                        std::memcmp(&pair_b[at], &frozen_b[row], sizeof(float)) == 0;
                }
            }
        }
    }
    parity = parity && same_row_position;
    for (const auto* values : {&base_a, &base_b, &pair_a, &pair_b, &single_a, &single_b}) {
        uint32_t first = 0, last = 0;
        std::memcpy(&first, values->data(), sizeof(first));
        std::memcpy(&last, values->data() + output_count + 1, sizeof(last));
        parity = parity && first == guard && last == guard;
    }
    std::vector<float> weight_row(n_in);
    std::vector<double> input_row(n_in);
    for (int matrix = 0; matrix < 2; ++matrix) {
        const auto& packed = matrix == 0 ? wa : wb;
        const auto& pair_result = matrix == 0 ? pair_a : pair_b;
        const auto& unpaired = matrix == 0 ? base_a : base_b;
        const auto& one_col = matrix == 0 ? single_a : single_b;
        if (ncols == 1) {
            for (std::size_t i = 1; i <= output_count; ++i)
                parity = parity && std::memcmp(&pair_result[i], &guard, sizeof(guard)) == 0;
        }
        for (int row = 0; row < n_out; ++row) {
            const uint8_t* weight = packed.data() + std::size_t(row) * (n_in / block_elems) * block_bytes;
            for (int block = 0; block < n_in / block_elems; ++block) {
                const uint8_t* packed_block = weight + std::size_t(block) * block_bytes;
                float* decoded = weight_row.data() + std::size_t(block) * block_elems;
                if (type == 8) qwada::dequantize_q8_0(packed_block, decoded);
                else qwada::dequantize_q6_K(packed_block, decoded);
            }
            for (int token = 0; token < ncols; ++token) {
                const auto* q = reinterpret_cast<const PairQ81Block*>(
                    host_q.data() + std::size_t(token) * qcol_bytes);
                for (int block = 0; block < n_in / 32; ++block) {
                    const float scale = k::f32_from_f16(q[block].d);
                    for (int i = 0; i < 32; ++i)
                        input_row[std::size_t(block) * 32 + i] = double(scale) * q[block].qs[i];
                }
                double reference = 0.0;
                for (int i = 0; i < n_in; ++i) reference += double(weight_row[i]) * input_row[i];
                const std::size_t at = std::size_t(token) * n_out + row + 1;
                const float value = unpaired[at];
                const double error = std::abs(double(value) - reference);
                max_abs_cpu = std::max(max_abs_cpu, error);
                max_rel_cpu = std::max(max_rel_cpu, error / std::max(std::abs(reference), 1.0e-30));
                parity = parity && std::isfinite(value) &&
                         std::memcmp(&unpaired[at], &one_col[at], sizeof(float)) == 0 &&
                         (ncols == 1 || std::memcmp(&pair_result[at], &unpaired[at], sizeof(float)) == 0) &&
                         error <= 5.0e-4 * std::max(1.0, std::abs(reference));
            }
        }
    }
    if (down && (ncols == 1 || ncols == 8)) {
        uint64_t hash = 14695981039346656037ull;
        for (const auto* values : {&base_a, &base_b}) {
            const auto* bytes = reinterpret_cast<const uint8_t*>(values->data() + 1);
            for (std::size_t i = 0; i < output_count * sizeof(float); ++i)
                hash = (hash ^ bytes[i]) * 1099511628211ull;
        }
        std::printf("Q8_0 down N=%d T=%d hash=%016llx\n", n_in, ncols, (unsigned long long) hash);
        const uint64_t expected = ncols == 1 ? (n_in == 512 ? 0x67ec428239cf5923ull : 0xb7e830f4b19703e1ull)
                                             : (n_in == 512 ? 0x090a63e6000cbaa1ull : 0x852daf24def0c393ull);
        parity = parity && hash == expected;
    }
    std::printf("native_mmvq_pair: type=%s N=%d M=%d T=%d %s same_row_position=%s "
                "previous_max_abs=0 previous_max_rel=0 "
                "cpu_max_abs=%.3e cpu_max_rel=%.3e\n",
                type == 8 ? "Q8_0" : "Q6_K", n_in, n_out, ncols, parity ? "PASS" : "FAIL",
                track_positions && ncols > 1 ? (same_row_position ? "PASS" : "FAIL") : "n/a",
                max_abs_cpu, max_rel_cpu);
    cudaFree(dwa); cudaFree(dwb); cudaFree(dx); cudaFree(dxq); cudaFree(d_base_a); cudaFree(d_base_b);
    cudaFree(d_pair_a); cudaFree(d_pair_b); cudaFree(d_single_a); cudaFree(d_single_b);
    return parity;
}

// Replay enough distinct matrices to cycle the weights through L2 without timing host submission.
// Without `pair` it times the down projection.
bool bench_shared(cudaStream_t s, int type, int width, PairLaunch pair) {
    namespace k = qwada::kernels;
    const int calls = pair ? 64 : 192;
    const int rows = pair ? width / 4 : 4 * width;
    const auto bytes = k::native_mmvq_weight_bytes(type, width, rows) * (pair ? 2 : 1);
    uint8_t *weights = nullptr, *input = nullptr;
    float* output = nullptr;
    cudaEvent_t begin, end;
    if (!ck(cudaMalloc(&weights, bytes * calls), "shared weights") ||
        !ck(cudaMalloc(&input, k::native_q8_1_bytes(width, 8)), "shared input") ||
        !ck(cudaMalloc(&output, sizeof(float) * rows * (pair ? 16 : 8)), "shared output") ||
        !ck(cudaMemset(weights, 0x11, bytes * calls), "fill shared weights") ||
        !ck(cudaMemset(input, 0x22, k::native_q8_1_bytes(width, 8)), "fill shared input") ||
        !ck(cudaEventCreate(&begin), "shared begin") || !ck(cudaEventCreate(&end), "shared end")) return false;
    for (int cols = pair ? 2 : 1; cols <= 8; ++cols) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        if (!ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture shared")) return false;
        for (int i = 0; i < calls; ++i) {
            auto* w = weights + i * bytes;
            if (pair) {
                if (!pair(type, w, w + bytes / 2, input, output, output + rows * cols,
                          width, rows, cols, s)) return false;
            } else {
                k::native_mmvq(type, w, input, output, width, rows, cols, s);
            }
        }
        if (!ck(cudaStreamEndCapture(s, &graph), "finish shared") ||
            !ck(cudaGraphInstantiate(&exec, graph, 0), "instantiate shared")) return false;
        float times[12];
        for (int i = -2; i < 12; ++i) {
            if (!ck(cudaEventRecord(begin, s), "start shared") || !ck(cudaGraphLaunch(exec, s), "launch shared") ||
                !ck(cudaEventRecord(end, s), "stop shared") || !ck(cudaEventSynchronize(end), "sync shared")) return false;
            if (i >= 0 && !ck(cudaEventElapsedTime(&times[i], begin, end), "time shared")) return false;
        }
        std::sort(times, times + 12);
        const double us = 500.0 * (times[5] + times[6]) / calls;
        std::printf("%s %s %d -> %d T=%d: %.3f us %.1f GB/s\n", type == 8 ? "Q8_0" : "Q6_K",
                    pair ? "gate/up" : "down", width, rows, cols, us, bytes / us / 1e3);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    cudaFree(weights);
    cudaFree(input);
    cudaFree(output);
    return true;
}

}  // namespace
