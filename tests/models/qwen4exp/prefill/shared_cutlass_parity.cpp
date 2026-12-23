#include "../../../exclusive_cuda.hpp"
#include "../../../../src/models/qwen4exp/prefill/shared_cutlass.hpp"
#include "qwada/models/qwen4exp/prefill/gemm.hpp"
#include "qwada/models/qwen4exp/prefill/kernels.hpp"
#include "qwada/models/qwen4exp/shape.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace {
namespace Q = qwada::models::qwen4exp;
namespace P = qwada::prefill;

void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("CUDA: %s\n", cudaGetErrorString(e));
        std::exit(2);
    }
}
template<class T> T* allocate(size_t n) {
    T* p;
    check(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
double value(uint16_t bits) { return __half2float(__ushort_as_half(bits)); }

struct Error {
    double abs = 0, rel = 0;
    void add(double a, double b) {
        const double e = std::abs(a - b);
        abs = std::max(abs, e);
        rel = std::max(rel, e / std::max(1e-8, std::abs(b)));
    }
};

template<class Product>
void measure(Product product, cudaEvent_t start, cudaEvent_t end, double flops) {
    std::vector<float> us[2];
    for (int rep = 0; rep < 10; ++rep) {
        for (int j = 0; j < 2; ++j) {
            const int which = (rep + j) % 2;
            check(cudaEventRecord(start));
            for (int i = 0; i < 10; ++i) product(which != 0);
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            float ms;
            check(cudaEventElapsedTime(&ms, start, end));
            if (rep >= 2) us[which].push_back(ms * 100);
        }
    }
    for (auto& v : us) {
        std::sort(v.begin(), v.end());
        const double mid = (v[3] + v[4]) * 0.5;
        std::printf("   %.2f us %.2f TFLOP/s", mid, flops / (mid * 1e6));
    }
}

bool run(int shape, bool bench) {
    Q::active_shape_index_ref() = shape;
    const int K = Q::active_shape().embd, F = Q::active_shape().ff, max_rows = 32768;
    const int short_chunk = shape == Q::kFlashShape ? 8192 : 12288;
    const int sizes[] = {short_chunk - 1, short_chunk, 16383, 16384, 24575, 24576, 31999, 32000, 32767, 32768};
    for (int t = 0; t <= max_rows + 1; ++t) {
        const bool fused = std::binary_search(std::begin(sizes), std::end(sizes), t);
        const bool tiled = fused && (shape == Q::kFlashShape ? t >= 16383 && t % 2 == 1 : t >= 24575);
        if (P::detail::shared_cutlass_rows(t) != fused || P::detail::shared_router_rows(t) != tiled)
            return false;
    }
    std::mt19937 rng(55);
    std::uniform_real_distribution<float> dist(-1, 1);
    std::vector<uint16_t> x(max_rows * K), w(2 * K * F);
    for (auto& v : x) v = __half_as_ushort(__float2half_rn(dist(rng)));
    for (auto& v : w) v = __half_as_ushort(__float2half_rn(dist(rng) * 0.04f));
    // Exercise positive and negative saturation on the first row.
    for (int k = 0; k < K; ++k) {
        w[k] = w[K + k] = w[F * K + k] = x[k];
        w[(F + 1) * K + k] = x[k] ^ 0x8000;
    }
    // Even panels cancel. A single FP32 chain would lose the small odd-panel term.
    if (shape == Q::kFlashShape) {
        std::fill_n(x.data() + K, K, 0);
        x[K] = x[2 * K - 64] = __half_as_ushort(__float2half_rn(4096.f));
        x[K + 32] = __half_as_ushort(__float2half_rn(1.f));
        auto* gate = w.data() + 2 * K;
        auto* up = gate + F * K;
        gate[0] = up[0] = x[K + 32];
        gate[32] = __half_as_ushort(__float2half_rn(1.f / 8192.f));
        gate[K - 64] = __half_as_ushort(__float2half_rn(-1.f));
        up[32] = up[K - 64] = 0;
    }
    auto* input = allocate<uint16_t>(x.size());
    auto* weights = allocate<uint16_t>(w.size());
    auto* out = allocate<uint16_t>((max_rows + 1) * F);
    auto* g = allocate<float>(max_rows * F);
    auto* u = allocate<float>(max_rows * F);
    check(cudaMemcpy(input, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
    check(cudaMemcpy(weights, w.data(), w.size() * 2, cudaMemcpyHostToDevice));
    P::Gemm gm;
    std::string err;
    if (!gm.init(nullptr, 2 * K * F, err)) {
        std::printf("%s\n", err.c_str());
        std::exit(2);
    }
    std::vector<uint16_t> fixed;
    bool ok = true;
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    for (int t : sizes) {
        auto product = [&](bool fused) {
            if (fused) {
                if (!P::detail::shared_cutlass(input, weights, out, t, nullptr)) std::exit(2);
            } else {
                gm.f16(input, weights, g, t, F, K);
                gm.f16(input, weights + K * F, u, t, F, K);
                P::swiglu_pair(g, u, out, t, nullptr);
            }
        };
        const int n = t * F;
        std::vector<uint16_t> old(n), now(n + F);
        check(cudaMemcpy(input + (t - 1) * K, x.data(), K * 2, cudaMemcpyHostToDevice));
        product(false);
        check(cudaMemcpy(old.data(), out, n * 2, cudaMemcpyDeviceToHost));
        check(cudaMemset(out, 0xff, (n + F) * 2));
        product(true);
        check(cudaMemcpy(now.data(), out, (n + F) * 2, cudaMemcpyDeviceToHost));
        if (shape == Q::kFlashShape) ok &= value(now[F + 2]) == 0.25;
        if (fixed.empty()) fixed.assign(now.begin(), now.begin() + F);
        ok &= std::equal(fixed.begin(), fixed.end(), now.begin()) &&
              std::equal(fixed.begin(), fixed.end(), now.begin() + n - F) &&
              std::all_of(now.begin() + n, now.end(), [](uint16_t v) { return v == 0xffff; });
        Error gpu, cpu;
        int changed = 0;
        for (int i = 0; i < n; ++i) {
            if (old[i] != now[i]) {
                ++changed;
                gpu.add(value(now[i]), value(old[i]));
            }
            if ((now[i] & 0x7c00) == 0x7c00) ok = false;
        }
        for (int row : {0, t / 2, std::max(0, t - 2)}) {
            for (int f = 0; f < F; ++f) {
                double a = 0, b = 0;
                for (int k = 0; k < K; ++k) {
                    const double v = value(x[row * K + k]);
                    a += v * value(w[f * K + k]);
                    b += v * value(w[(F + f) * K + k]);
                }
                const double ref = std::clamp(a / (1.0 + std::exp(-a)) * b, -65504.0, 65504.0);
                const double y = value(now[row * F + f]);
                cpu.add(y, ref);
                ok &= std::abs(y - ref) <= 0.001 * (1 + std::abs(ref));
            }
        }
        check(cudaMemcpy(input + (t - 1) * K, x.data() + (t - 1) * K, K * 2, cudaMemcpyHostToDevice));
        ok &= changed == 0;
        std::printf("K=%d T=%d changed=%d GPU abs %.6g rel %.6g CPU abs %.6g rel %.6g", K, t, changed,
                    gpu.abs, gpu.rel, cpu.abs, cpu.rel);
        if (bench) measure(product, start, end, 4.0 * t * K * F);
        std::printf("\n");
    }
    const int E = Q::active_shape().n_expert;
    auto bits = [](float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); };
    auto bf = [](uint16_t v) { return (double) __bfloat162float(__ushort_as_bfloat16(v)); };
    for (auto& v : x) v = bits(dist(rng));
    for (auto& v : w) v = bits(dist(rng) * 0.04f);
    check(cudaMemcpy(input, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
    check(cudaMemcpy(weights, w.data(), w.size() * 2, cudaMemcpyHostToDevice));
    for (int t : sizes) {
        if (!P::detail::shared_router_rows(t)) continue;
        // Store the scalar gate after the logits. One extra row detects a tail overrun.
        const int n = t * (E + 1);
        auto product = [&](bool tiled) {
            if (tiled) {
                if (!P::detail::shared_router(gm, input, weights, weights + E * K, u, u + t * E, t)) std::exit(2);
            } else {
                gm.bf16(input, weights, g, t, E, K);
                gm.bf16(input, weights + E * K, g + t * E, t, 1, K);
            }
        };
        std::vector<float> old(n), now(n + E);
        check(cudaMemset(u, 0, now.size() * sizeof(float)));
        product(false);
        product(true);
        check(cudaMemcpy(old.data(), g, n * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(now.data(), u, now.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const bool same = std::memcmp(now.data(), old.data(), n * sizeof(float)) == 0;
        ok &= same && std::all_of(now.begin() + n, now.end(), [](float v) { return v == 0.f; });
        Error cpu;
        for (int i : {0, 8191, 8192, t - 1}) {
            for (int j = 0; j <= E; ++j) {
                double ref = 0;
                for (int k = 0; k < K; ++k) ref += bf(x[i * K + k]) * bf(w[j * K + k]);
                const double y = now[j == E ? t * E + i : i * E + j];
                cpu.add(y, ref);
                ok &= std::abs(y - ref) <= 0.001 * (1 + std::abs(ref));
            }
        }
        std::printf("router K=%d T=%d identical=%d CPU abs %.6g rel %.6g", K, t, (int) same, cpu.abs, cpu.rel);
        if (bench) measure(product, start, end, 2.0 * t * K * (E + 1));
        std::printf("\n");
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    check(cudaFree(input));
    check(cudaFree(weights));
    check(cudaFree(out));
    check(cudaFree(g));
    check(cudaFree(u));
    return ok;
}
}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--exclusive-cuda")) {
            if (!qwada::test::claim_cuda()) return 2;
        } else if (!std::strcmp(argv[i], "--bench")) bench = true;
        else return 2;
    }
    bool ok = run(Q::kA3bShape, bench);
    ok &= run(Q::kFlashShape, bench);
    std::printf("shared_cutlass_parity %s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
