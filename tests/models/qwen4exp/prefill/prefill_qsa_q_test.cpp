// tests/models/qwen4exp/prefill/prefill_qsa_q_test.cpp - q_norm_rope (the query heads' split, RMS norm and rotary in
// one kernel) against the three calls it replaces (split_q, rms_rows, rope) (GPU, synthetic, no model):
//
//   1. the queries bitwise equal to the three calls' at chunk widths from 1 to a long prompt's chunk, at positions 0
//      and deep in the context, unscaled and with YaRN scaling;
//   2. unless --no-bench: us per call of both at a long prompt's chunk, and GB/s of the bytes the fused kernel moves.
//
//     build/prefill_qsa_q_test [--no-bench]
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "basalt/models/qwen4exp/shape.hpp"

namespace P = basalt::prefill;
namespace K = basalt::kernels;

namespace {

constexpr int HD = 256;
int H = 24;   // the active shape's query heads
int g_fail = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) { std::printf("FAIL: %s\n", what.c_str()); ++g_fail; }
}
bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
    ++g_fail;
    return false;
}

}  // namespace

int run_shape(bool bench) {
    constexpr int64_t TM = 16384;
    std::mt19937 rng(20261127);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> pick(0, 99);
    std::vector<float> qf((size_t) TM * H * 512), w(HD);
    for (float& v : qf) v = nd(rng) * (pick(rng) == 0 ? 20.0f : 1.0f);   // a few outliers, as real rows have
    for (float& v : w) v = 1.0f + 0.25f * nd(rng);
    float *d_qf = nullptr, *d_w = nullptr, *d_a = nullptr, *d_b = nullptr;
    if (!ck(cudaMalloc((void**) &d_qf, qf.size() * 4), "malloc") || !ck(cudaMalloc((void**) &d_w, HD * 4), "malloc") ||
        !ck(cudaMalloc((void**) &d_a, (size_t) TM * H * HD * 4), "malloc") ||
        !ck(cudaMalloc((void**) &d_b, (size_t) TM * H * HD * 4), "malloc"))
        return 1;
    cudaMemcpy(d_qf, qf.data(), qf.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w.data(), HD * 4, cudaMemcpyHostToDevice);
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    constexpr float eps = 1e-6f;
    auto three = [&](int64_t T, int64_t p0, const K::RopeScaling& sc) {
        P::split_q(d_qf, d_a, T, st);
        P::rms_rows(d_a, d_w, T * H, HD, HD, eps, st);
        P::rope(d_a, T, H, HD, H * HD, p0, sc, st);
    };
    auto fused = [&](int64_t T, int64_t p0, const K::RopeScaling& sc) { P::q_norm_rope(d_qf, d_w, eps, d_b, T, p0, sc, st); };

    K::RopeScaling none;
    K::RopeScaling yarn;
    yarn.type = K::RopeScalingType::YaRN;
    yarn.factor = 4.0;
    yarn.ext_factor = 1.0;
    const int64_t widths[] = {1, 7, 31, 256, 1000, 4099, TM};
    const int64_t positions[] = {0, 200000};
    for (const K::RopeScaling* sc : {&none, &yarn}) {
        for (int64_t p0 : positions) {
            for (int64_t T : widths) {
                cudaMemset(d_a, 0xff, (size_t) T * H * HD * 4);
                cudaMemset(d_b, 0x7f, (size_t) T * H * HD * 4);
                three(T, p0, *sc);
                fused(T, p0, *sc);
                if (!ck(cudaStreamSynchronize(st), "run")) return 1;
                const size_t e = (size_t) T * H * HD;
                std::vector<uint32_t> a(e), b(e);
                cudaMemcpy(a.data(), d_a, e * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(b.data(), d_b, e * 4, cudaMemcpyDeviceToHost);
                size_t bad = 0;
                for (size_t i = 0; i < e; ++i) bad += a[i] != b[i];
                std::printf("%s pos0=%-6lld T=%-6lld values differing from the three calls: %zu of %zu\n",
                            sc == &none ? "unscaled" : "yarn x4 ", (long long) p0, (long long) T, bad, e);
                expect(bad == 0, "q_norm_rope differs from split_q + rms_rows + rope");
            }
        }
    }

    if (bench) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        auto time = [&](auto&& f) {
            for (int i = 0; i < 5; ++i) f();
            cudaEventRecord(e0, st);
            constexpr int reps = 50;
            for (int i = 0; i < reps; ++i) f();
            cudaEventRecord(e1, st);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            return 1000.0f * ms / reps;
        };
        const float t3 = time([&] { three(TM, 0, none); }), t1 = time([&] { fused(TM, 0, none); });
        const double bytes = 2.0 * (double) TM * H * HD * 4;   // the query halves in, the queries out
        std::printf("bench T=%lld: three calls %.1f us; q_norm_rope %.1f us (%.2fx, %.0f GB/s)\n", (long long) TM, t3,
                    t1, t3 / t1, bytes / t1 / 1e3);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
    cudaFree(d_qf);
    cudaFree(d_w);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaStreamDestroy(st);
    return 0;
}

int main(int argc, char** argv) {
    bool bench = true;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--no-bench") == 0) bench = false;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { std::printf("no CUDA device: skipped\n"); return 77; }
    namespace Q = basalt::models::qwen4exp;
    for (int i = 0; i < Q::kShapeCount; ++i) {
        Q::active_shape_index_ref() = i;
        H = Q::active_shape().heads;
        std::printf("-- %d query heads\n", H);
        if (run_shape(bench)) return 1;
    }
    std::printf("prefill_qsa_q_test: %s\n", g_fail ? "FAIL" : "OK");
    return g_fail ? 1 : 0;
}
