#include "../../../exclusive_cuda.hpp"
#include "qwada/artifact/dequant.hpp"
#include "qwada/ggml/ggml.h"
#include "qwada/kernels/bf16_bits.hpp"
#include "qwada/kernels/dequant_bf16.hpp"
#include "qwada/kernels/f16_bits.hpp"
#include "qwada/models/qwen4exp/kernels/ngram.hpp"
#include "qwada/models/qwen4exp/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = qwada::kernels;
namespace p = qwada::prefill;

namespace {

void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(2);
}

template <typename Launch>
double time_us(Launch launch) {
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    for (int r = 0; r < 3; ++r) launch();
    check(cudaEventRecord(start));
    constexpr int repeats = 20;
    for (int r = 0; r < repeats; ++r) launch();
    check(cudaEventRecord(end));
    check(cudaEventSynchronize(end));
    float ms;
    check(cudaEventElapsedTime(&ms, start, end));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    return 1000.0 * ms / repeats;
}

bool verify(int type, int cols, std::mt19937& rng) {
    constexpr int tokens = 8192;
    constexpr int rows = tokens * k::PLE_N_HEADS;
    const int64_t count = (int64_t) rows * cols;
    const bool bf16_input = type == 30;
    const auto* traits = ggml_get_type_traits(static_cast<ggml_type>(type));
    const size_t block_bytes = bf16_input ? 2 : traits->type_size;
    const size_t row_bytes = bf16_input ? cols * 2 : cols / 32 * block_bytes;
    const size_t bytes = rows * row_bytes;
    uint8_t* raw;
    float *cpu, *arena;
    uint16_t *out_bf, *out_fp, *old_bf, *old_fp;
    check(cudaMallocHost(&raw, bytes));
    check(cudaMallocHost(&cpu, count * sizeof(float)));
    check(cudaMalloc(&arena, count * sizeof(float)));
    for (auto out : {&out_bf, &out_fp, &old_bf, &old_fp}) check(cudaMalloc(out, count * sizeof(uint16_t)));
    for (size_t i = 0; i < bytes; ++i) raw[i] = (uint8_t) rng();
    for (size_t i = 0; i < bytes; i += block_bytes) {
        uint16_t bits = (uint16_t) rng();
        const uint16_t exponent = bf16_input ? 0x7f80u : 0x7c00u;
        if ((bits & exponent) == exponent) bits ^= bf16_input ? 0x0080u : 0x0400u;
        std::memcpy(raw + i, &bits, sizeof(bits));
    }
    for (int row = 0; row < rows; ++row) {
        const auto* src = raw + row * row_bytes;
        auto* dst = cpu + (int64_t) row * cols;
        if (bf16_input) k::bf16_dequant_row(src, dst, cols);
        else if (type == GGML_TYPE_IQ4_NL) k::iq4nl_dequant_row(src, dst, cols);
        else for (int col = 0; col < cols; col += 32) {
            const auto* block = src + col / 32 * block_bytes;
            if (type == GGML_TYPE_Q5_0) qwada::dequantize_q5_0(block, dst + col);
            else qwada::dequantize_q8_0(block, dst + col);
        }
    }

    auto* bf = reinterpret_cast<uint16_t*>(arena);
    bool ok = true;
    for (const int width : {1, 7, tokens}) {
        const int first = tokens - width;
        const int64_t n = (int64_t) width * k::PLE_N_HEADS * cols;
        const int64_t offset = (int64_t) first * k::PLE_N_HEADS * cols;
        const auto* src = raw + (size_t) first * k::PLE_N_HEADS * row_bytes;
        const size_t packed = (size_t) width * k::PLE_N_HEADS * row_bytes;
        check(cudaMemcpy(arena, cpu + offset, n * sizeof(float), cudaMemcpyHostToDevice));
        p::to_f16(arena, old_fp, n, nullptr);
        p::to_bf16(arena, old_bf, n, nullptr);
        auto* upload = bf16_input ? bf : bf + n;
        check(cudaMemcpy(upload, src, packed, cudaMemcpyHostToDevice));
        if (!bf16_input) k::unpack_ple_inputs(type, upload, n, bf, nullptr, nullptr);
        std::vector<uint16_t> b16(n), f16(n), want_bf(n), want_fp(n);
        check(cudaMemcpy(b16.data(), bf, n * 2, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(want_bf.data(), old_bf, n * 2, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(want_fp.data(), old_fp, n * 2, cudaMemcpyDeviceToHost));
        ok &= b16 == want_bf;
        const uint8_t* slice = src - k::PLE_N_HEADS * row_bytes * (first > 0);
        const size_t skip = src - slice;
        check(cudaMemcpy(arena, slice, packed + skip, cudaMemcpyHostToDevice));
        const auto* batch = reinterpret_cast<uint8_t*>(arena) + skip;
        if (!bf16_input) {
            k::unpack_ple_inputs(type, batch, n, out_bf, nullptr, nullptr);
            check(cudaMemcpy(b16.data(), out_bf, n * 2, cudaMemcpyDeviceToHost));
            ok &= b16 == want_bf;
        }
        k::unpack_ple_inputs(type, batch, n, out_bf, out_fp, nullptr);
        check(cudaMemcpy(b16.data(), out_bf, n * 2, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(f16.data(), out_fp, n * 2, cudaMemcpyDeviceToHost));
        ok &= b16 == want_bf && f16 == want_fp;
        std::vector<float> oracle(cols);
        for (int64_t i = 0; i < n; i += cols) {
            const auto* row = src + (size_t) (i / cols) * row_bytes;
            if (bf16_input) {
                for (int j = 0; j < cols; ++j)
                    oracle[j] = k::f32_from_bf16((uint16_t) (row[2 * j] | (row[2 * j + 1] << 8)));
            } else traits->to_float(row, oracle.data(), cols);
            for (int j = 0; j < cols; ++j)
                ok &= b16[i + j] == k::bf16_from_f32(oracle[j]) && f16[i + j] == k::f16_from_f32(oracle[j]);
        }
    }

    const auto old = [&](bool pair) {
        check(cudaMemcpyAsync(arena, cpu, count * sizeof(float), cudaMemcpyHostToDevice));
        p::to_bf16(arena, old_bf, count, nullptr);
        if (pair) p::to_f16(arena, old_fp, count, nullptr);
    };
    const auto packed = [&] {
        check(cudaMemcpyAsync(arena, raw, bytes, cudaMemcpyHostToDevice));
        if (!bf16_input) k::unpack_ple_inputs(type, arena, count, out_bf, nullptr, nullptr);
    };
    const auto pair = [&] {
        check(cudaMemcpyAsync(arena, raw, bytes, cudaMemcpyHostToDevice));
        k::unpack_ple_inputs(type, arena, count, out_bf, out_fp, nullptr);
    };
    const double old_single_us = time_us([&] { old(false); });
    const double packed_us = time_us(packed);
    const double old_pair_us = time_us([&] { old(true); });
    const double packed_pair_us = time_us(pair);
    const double unpack_us = time_us([&] { k::unpack_ple_inputs(type, arena, count, out_bf, out_fp, nullptr); });
    std::printf("type %d, width %d: %s; upload + convert BF16 %.1f -> %.1f us, pair %.1f -> %.1f us; "
                "pair kernel %.1f us, %.1f GB/s\n",
                type, cols, ok ? "bitwise equal to old kernels and CPU (max abs/rel 0)" : "DIFFERS",
                old_single_us, packed_us, old_pair_us, packed_pair_us, unpack_us,
                (bytes + count * 4) / (unpack_us * 1000.0));
    for (auto out : {out_bf, out_fp, old_bf, old_fp}) check(cudaFree(out));
    check(cudaFree(arena));
    check(cudaFreeHost(cpu));
    check(cudaFreeHost(raw));
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--exclusive-cuda") && !qwada::test::claim_cuda()) return 1;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    std::mt19937 rng(31);
    bool ok = true;
    for (int type : {6, 8, 20, 30})
        for (int cols : {128, 160}) ok &= verify(type, cols, rng);
    return ok ? 0 : 1;
}
