#include "../../../exclusive_cuda.hpp"
#include "../../../../src/models/qwen4exp/prefill/hc_cutlass.hpp"
#include "../../../../src/models/qwen4exp/prefill/hc_pair.hpp"
#include "qwada/models/qwen4exp/prefill/kernels.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace P = qwada::prefill;
namespace Q = qwada::models::qwen4exp;
using P::detail::HcPair;

void check(cudaError_t rc) {
    if (rc == cudaSuccess) return;
    std::printf("CUDA: %s\n", cudaGetErrorString(rc));
    std::exit(2);
}
template<class T> T* allocate(size_t n) {
    T* p;
    check(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
template<class T> std::vector<T> download(const T* p, size_t n) {
    std::vector<T> host(n);
    check(cudaMemcpy(host.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}
double bf(uint16_t v) { return std::bit_cast<float>((uint32_t) v << 16); }

struct Errors {
    double abs = 0, rel = 0;
    bool ok = true;

    // Normalize each row by its largest reference value so cancellation does not dominate the report.
    template<class Output, class Reference>
    void row(int cols, Output got, Reference ref, double rtol) {
        double delta = 0, scale = 0;
        for (int i = 0; i < cols; ++i) {
            const double expected = ref(i), error = std::abs(got(i) - expected);
            ok &= std::isfinite(error) && error <= 3e-5 + rtol * std::abs(expected);
            delta = std::max(delta, error);
            scale = std::max(scale, std::abs(expected));
        }
        abs = std::max(abs, delta);
        rel = std::max(rel, delta / std::max(scale, 1e-8));
    }
};

template<class Run>
void measure(Run run, double flops) {
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    std::vector<float> times[2];
    for (int rep = 0; rep < 22; ++rep) {
        for (int i = 0; i < 2; ++i) {
            const int arm = (rep + i) % 2;
            check(cudaEventRecord(start));
            run(arm != 0);
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            float ms;
            check(cudaEventElapsedTime(&ms, start, end));
            if (rep >= 4) times[arm].push_back(ms * 1000);
        }
    }
    for (auto& v : times) {
        std::sort(v.begin(), v.end());
        const double us = (v[8] + v[9]) * 0.5;
        std::printf("  %s %.2f us %.2f TFLOP/s", &v == times ? "baseline" : "fused", us, flops / (us * 1e6));
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
}

bool run(int shape, bool bench) {
    Q::active_shape_index_ref() = shape;
    const int width = Q::active_shape().hc_dim(), rank = Q::active_shape().lr;
    constexpr int max_rows = 32768;
    std::mt19937 rng(5831);
    std::vector<uint16_t> x(max_rows * width), weights((rank + 4) * width);
    for (auto* v : {&x, &weights})
        for (auto& b : *v) b = (uint16_t) ((rng() & 0x81ff) | 0x3d00);
    auto* input = allocate<uint16_t>(x.size());
    auto* down = allocate<uint16_t>(rank * width);
    auto* inject = allocate<uint16_t>(4 * width);
    auto* lo = allocate<float>(max_rows * rank);
    auto* lo16 = allocate<uint16_t>(max_rows * rank);
    auto* inj = allocate<float>(max_rows * 4);
    check(cudaMemcpy(input, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
    check(cudaMemcpy(down, weights.data(), rank * width * 2, cudaMemcpyHostToDevice));
    check(cudaMemcpy(inject, weights.data() + rank * width, 4 * width * 2, cudaMemcpyHostToDevice));
    P::Gemm gm;
    std::string err;
    if (!gm.init(nullptr, P::detail::GEMM_SCRATCH, err)) {
        std::printf("%s\n", err.c_str());
        return false;
    }
    HcPair pair;
    auto weight = [&](const void* data, int rows) {
        qwada::core::WeightRef w{};
        w.data = data;
        w.kind = qwada::core::WeightKind::Bf16InF32;
        w.ne0 = width;
        w.ne1 = rows;
        return w;
    };
    const auto wi = weight(inject, 4);
    bool ok = true;
    uint64_t hash = 14695981039346656037ull;
    for (bool packed : {false, true}) {
        const auto wd = weight(packed ? qwada::kernels::hc8_adopt(down, rank, width) : down, rank);
        if (!wd.data) return false;
        auto unpack = [&] {
            const auto* w = gm.bf16_rows((const uint16_t*) wd.data, rank, width);
            if (!w) std::exit(2);
            return w;
        };
        const auto expanded = download(unpack(), rank * width);
        for (int t : {255, 256, 8191, 8192, 16384, 16385, 24576, 32767}) {
            auto fused = [&](int skip) {
                if (!P::detail::hc_cutlass(input + skip * width, unpack(), inject, lo16, inj, t - skip, nullptr))
                    std::exit(2);
            };
            auto product = [&](bool candidate) {
                if (candidate) return fused(0);
                if (HcPair::supports(t)) {
                    auto rows = [&](int64_t i, int64_t) { return input + i * width; };
                    if (!pair.run(gm, t, rows, wd, wi, lo, inj)) std::exit(2);
                } else {
                    gm.bf16_w(input, (const uint16_t*) wd.data, lo, t, rank, width);
                    gm.bf16_w(input, inject, inj, t, 4, width);
                }
                P::gr_silu(lo, lo16, t, nullptr);
            };
            product(false);
            const auto ref_lo = download(lo16, t * rank);
            const auto ref_inj = download(inj, t * 4);
            check(cudaMemset(lo16, 0xff, (t + 1) * rank * 2));
            check(cudaMemset(inj, 0xff, (t + 1) * 4 * sizeof(float)));
            product(true);
            const auto low = download(lo16, (t + 1) * rank);
            const auto scale = download(inj, (t + 1) * 4);
            for (int i = 0; i < t * rank; ++i) hash = (hash ^ low[i]) * 1099511628211ull;
            for (int i = 0; i < t * 4; ++i) hash = (hash ^ std::bit_cast<uint32_t>(scale[i])) * 1099511628211ull;
            ok &= std::all_of(low.end() - rank, low.end(), [](uint16_t v) { return v == 0xffff; });
            ok &= std::all_of(scale.end() - 4, scale.end(), [](float v) { return std::bit_cast<uint32_t>(v) == 0xffffffffu; });

            Errors gpu_lo, gpu_inj, cpu_lo, cpu_inj;
            for (int row = 0; row < t; ++row) {
                auto activation = [&](int j) { return bf(low[row * rank + j]); };
                auto injection = [&](int j) { return scale[row * 4 + j]; };
                // Two FP32 reductions can round to adjacent BF16 values.
                gpu_lo.row(rank, activation, [&](int j) { return bf(ref_lo[row * rank + j]); }, 0.008);
                gpu_inj.row(4, injection, [&](int j) { return ref_inj[row * 4 + j]; }, 2e-5);
                if (row != 0 && row != 63 && row != t / 2 && row != t - 1) continue;
                auto dot = [&](const uint16_t* w) {
                    double sum = 0;
                    for (int k = 0; k < width; ++k) sum += bf(x[row * width + k]) * bf(w[k]);
                    return sum;
                };
                cpu_lo.row(rank, activation, [&](int j) {
                    const double v = dot(expanded.data() + j * width) / 4;
                    return v / (1 + std::exp(-v));
                }, 0.004);
                cpu_inj.row(4, injection, [&](int j) { return dot(weights.data() + (rank + j) * width); }, 2e-5);
            }
            // Removing the first token changes both the height and the position of every surviving row.
            fused(1);
            const auto shifted = download(lo16, (t - 1) * rank);
            const auto shifted_inj = download(inj, (t - 1) * 4);
            const bool same = std::equal(shifted.begin(), shifted.end(), low.begin() + rank) &&
                              std::memcmp(shifted_inj.data(), scale.data() + 4, shifted_inj.size() * sizeof(float)) == 0;
            ok &= same && gpu_lo.ok && gpu_inj.ok && cpu_lo.ok && cpu_inj.ok;
            std::printf("K=%d T=%d %s shifted=%d max abs/worst row rel GPU lo %.5g/%.5g inj %.5g/%.5g "
                        "CPU lo %.5g/%.5g inj %.5g/%.5g", width, t, packed ? "HC8" : "BF16", (int) same,
                        gpu_lo.abs, gpu_lo.rel, gpu_inj.abs, gpu_inj.rel, cpu_lo.abs, cpu_lo.rel, cpu_inj.abs, cpu_inj.rel);
            if (bench && packed && (t == 8191 || t == 16384 || t == 24576 || t == 32767))
                measure(product, 2.0 * t * width * (rank + 4));
            std::printf("\n");
        }
    }
    std::printf("K=%d fused output hash %016llx\n", width, (unsigned long long) hash);
    check(cudaFree(input));
    check(cudaFree(down));
    check(cudaFree(inject));
    check(cudaFree(lo));
    check(cudaFree(lo16));
    check(cudaFree(inj));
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
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    bool ok = run(Q::kA3bShape, bench);
    ok &= run(Q::kFlashShape, bench);
    std::printf("hc_cutlass_parity %s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
