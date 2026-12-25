// tests/models/qwen4exp/kernels/proxy_cols.hpp - several columns in one two-stage pick against one call per column: the
// same picks and probability bits, and the warm time of both.  Shared by the parity tests of the three draft heads.
#pragma once

#include "qwada/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

/// `scratch_bytes(cols)`: the pick's scratch; `pick(xq, cols, id, p, scratch)` queues it on `s`.  True when every bit agrees.
template <typename Bytes, typename Pick>
bool proxy_cols_agree(const char* what, int n_in, cudaStream_t s, Bytes scratch_bytes, Pick pick) {
    namespace k = qwada::kernels;
    constexpr int C = 16;
    std::mt19937 rng(77);
    std::normal_distribution<float> nd;
    std::vector<float> xh((size_t) C * n_in);
    // a zero column and a narrow one (more rows near the best than are rescored), then wider and wider spreads
    for (int c = 0; c < C; ++c)
        for (int i = 0; i < n_in; ++i) xh[(size_t) c * n_in + i] = (c == 0 ? 0.0f : 0.02f * (float) (c * c)) * nd(rng);
    float *x = nullptr, *p = nullptr;
    int* id = nullptr;
    char* xq = nullptr;
    void* scratch = nullptr;
    const size_t col = k::native_q8_1_bytes(n_in, 1), sb = scratch_bytes(C);
    if (cudaMalloc(&x, xh.size() * 4) != cudaSuccess || cudaMalloc(&p, 2 * C * 4) != cudaSuccess ||
        cudaMalloc(&id, 2 * C * 4) != cudaSuccess || cudaMalloc(&xq, C * col) != cudaSuccess ||
        cudaMalloc(&scratch, sb) != cudaSuccess) {
        std::printf("%s columns: out of memory\n", what);
        return false;
    }
    cudaMemsetAsync(scratch, 0, sb, s);   // on s, which does not wait for work outside it
    cudaMemcpyAsync(x, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice, s);
    for (int c = 0; c < C; ++c) k::native_quantize_q8_1(x + (size_t) c * n_in, xq + (size_t) c * col, n_in, 1, s);
    int bad = 0;
    for (int n : {1, 2, 3, 4, 5, 8, 16})
        for (int first : {0, C - n}) {
            cudaMemsetAsync(id, 0xff, 2 * C * 4, s);
            cudaMemsetAsync(p, 0xff, 2 * C * 4, s);
            pick(xq + (size_t) first * col, n, id, p, scratch);
            for (int c = 0; c < n; ++c) pick(xq + (size_t) (first + c) * col, 1, id + C + c, p + C + c, scratch);
            cudaStreamSynchronize(s);
            int hi[2 * C];
            uint32_t hp[2 * C];
            cudaMemcpy(hi, id, sizeof hi, cudaMemcpyDeviceToHost);
            cudaMemcpy(hp, p, sizeof hp, cudaMemcpyDeviceToHost);
            for (int c = 0; c < C; ++c) bad += c < n ? hi[c] != hi[C + c] || hp[c] != hp[C + c] : hi[c] != -1;
        }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    std::printf("%s columns against one call each: %s (%d)", what, bad ? "FAIL" : "bitwise", bad);
    char* const wide = xq + (size_t) 8 * col;   // spreads as a head's logits have
    for (int n : {1, 2, 4, 8}) {
        float ms[2] = {0, 0};
        for (int v = 0; v < 2; ++v) {
            for (int it = 0; it < 105; ++it) {
                if (it == 5) cudaEventRecord(e0, s);
                if (v == 0) pick(wide, n, id, p, scratch);
                else for (int c = 0; c < n; ++c) pick(wide + (size_t) c * col, 1, id + c, p + c, scratch);
            }
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms[v], e0, e1);
        }
        std::printf("%s %d: %.1f us, one by one %.1f us", n == 1 ? " | warm" : ";", n, 10.0f * ms[0], 10.0f * ms[1]);
    }
    std::printf("\n");
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(x); cudaFree(p); cudaFree(id); cudaFree(xq); cudaFree(scratch);
    return cudaGetLastError() == cudaSuccess && bad == 0;
}
