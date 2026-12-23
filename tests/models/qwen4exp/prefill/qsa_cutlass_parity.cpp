#include "../../../exclusive_cuda.hpp"
#include "../../../../src/models/qwen4exp/prefill/qsa_cutlass.hpp"
#include "qwada/models/qwen4exp/kernels/mrope.hpp"
#include "qwada/models/qwen4exp/prefill/gemm.hpp"
#include "qwada/models/qwen4exp/prefill/kernels.hpp"
#include "qwada/models/qwen4exp/shape.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
namespace P = qwada::prefill;
namespace Q = qwada::models::qwen4exp;
namespace K = qwada::kernels;
constexpr float eps = 1e-6f;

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
template<class T> T* upload(const std::vector<T>& v) {
    auto* p = allocate<T>(v.size());
    check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
bool guard(const float* p, int n) {
    std::vector<uint32_t> v(n);
    check(cudaMemcpy(v.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
    return std::all_of(v.begin(), v.end(), [](uint32_t u) { return u == 0xffffffffu; });
}

double half_value(uint16_t bits) { return __half2float(__ushort_as_half(bits)); }
struct Errors {
    double rope = 0, norm = 0, gate = 0, peak = 0, relative = 0;
    double error(float got, double want) {
        const double abs = std::abs(got - want);
        peak = std::max(peak, std::abs(want));
        if (want != 0) relative = std::max(relative, abs / std::abs(want));
        return abs;
    }
    bool sample(const uint16_t* input, const uint16_t* weight, const float* scale, const float* got,
                int width, int pos, const int32_t* tab, const K::RopeScaling& sc) {
        double y[512]{}, ss = 0, cd[2];
        for (int j = 0; j < 512; ++j) {
            for (int k = 0; k < width; ++k) y[j] += half_value(input[k]) * half_value(weight[j * width + k]);
            if (j < 256) ss += y[j] * y[j];
        }
        for (int j = 0; j < 256; ++j) y[j] *= scale[j] / std::sqrt(ss / 256 + eps);
        sc.corr_dims(64, cd);
        bool ok = true;
        for (int i = 0; i < 32; ++i) {
            const int p = tab ? tab[pos * 3 + i % 3] : pos;
            const double mix = sc.ext_factor * (1 - std::clamp((i - cd[0]) / std::max(0.001, cd[1] - cd[0]), 0., 1.));
            const double theta = p * std::pow(sc.freq_base, -i / 32.) * (mix + (1 - mix) * sc.freq_scale());
            const double a = y[i] * sc.mscale(), b = y[i + 32] * sc.mscale();
            const double c = std::cos(theta), s = std::sin(theta);
            const double first = error(got[i], a * c - b * s);
            const double delta = std::max(first, error(got[i + 32], a * s + b * c));
            rope = std::max(rope, delta);
            // FP32 frequency rounding accumulates phase error with position.
            ok &= delta <= 5e-5 + 3e-7 * p * std::hypot(a, b);
        }
        for (int j = 64; j < 256; ++j) norm = std::max(norm, error(got[j], y[j]));
        for (int j = 256; j < 512; ++j) gate = std::max(gate, error(got[j], y[j]));
        return ok && norm <= 5e-5 && gate <= 5e-5;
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
            run(arm != 0, 0);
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
    const int width = Q::active_shape().embd, heads = Q::active_shape().heads;
    // Check dispatch against the full projection sweep, including the shorter second interval.
    int paired = 0;
    for (int t = 4094; t <= 32769; ++t) {
        if (P::detail::qsa_q_cutlass_rows(t) != (t >= 4095 && t <= 32768)) return false;
        if (P::detail::qsa_q_two_sums(t)) ++paired;
    }
    if (paired != (Q::shape_is_flash() ? 960 : 2421)) return false;
    if (Q::shape_is_flash()) {
        for (int t : {4417, 4480, 6785, 6912, 7873, 7936, 9921, 9984})
            if (!P::detail::qsa_q_two_sums(t)) return false;
        for (int t : {4416, 4481, 6784, 6913, 7872, 7937, 9920, 9985})
            if (P::detail::qsa_q_two_sums(t)) return false;
    }
    const int n = heads * 512, capacity = bench ? 32767 : 16384;
    std::mt19937 rng(7853);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<uint16_t> x(capacity * width), w(n * width);
    std::vector<float> scale(256);
    std::vector<int32_t> table((capacity + 17) * 3);
    for (auto& v : x) v = __half_as_ushort(__float2half_rn(dist(rng)));
    for (auto& v : w) v = __half_as_ushort(__float2half_rn(dist(rng) * 0.04f));
    for (auto& v : scale) v = 1.f + 0.25f * dist(rng);
    for (int i = 0; i < capacity + 17; ++i) {
        table[3 * i] = 31;
        table[3 * i + 1] = 31 + i / 64;
        table[3 * i + 2] = 31 + i % 64;
    }
    auto *input = upload(x), *weights = upload(w);
    auto* mtab = upload(table);
    auto *norm = upload(scale), *angles = allocate<float>((capacity + 1) * 64);
    auto *qf = allocate<float>((capacity + 1) * n), *q = allocate<float>((capacity + 1) * n / 2);
    P::Gemm gm;
    std::string err;
    if (!gm.init(nullptr, 0, err)) {
        std::printf("%s\n", err.c_str());
        return false;
    }
    K::RopeScaling none, yarn;
    yarn.type = K::RopeScalingType::YaRN;
    yarn.factor = 4;
    yarn.ext_factor = 1;
    bool ok = true;
    for (int t : {4096, 4101, 4479, 8191, 16384, 32767}) {
        if (t > capacity) continue;
        const bool image = t == 4101;
        const auto& sc = t == 4101 || t == 8191 ? yarn : none;
        const int pos0 = t == 8191 ? 200000 : 17;
        K::mrope_table_set(image ? mtab : nullptr);
        auto project = [&](bool fused, int skip) {
            if (!fused) {
                gm.f16(input, weights, qf, t, n, width);
                P::q_norm_rope(qf, norm, eps, q, t, pos0, sc, nullptr);
            } else if (!P::detail::qsa_q_cutlass(input + skip * width, weights, norm, qf, q, angles, t - skip,
                                                  pos0 + skip, eps, sc, nullptr)) std::exit(2);
        };
        // Keep a single snapshot with each head's normalized Q followed by its gate.
        std::vector<float> snapshot(t * n), full(256 * n), query(256 * n / 2);
        uint64_t hash[2] = {14695981039346656037ull, 14695981039346656037ull};
        size_t bad[3]{};
        bool guards = true;
        for (int pass = 0; pass < 3; ++pass) {
            const int skip = pass == 2, rows = t - skip;
            check(cudaMemset(qf, 0xff, (rows + 1) * n * sizeof(float)));
            check(cudaMemset(q, 0xff, (rows + 1) * n / 2 * sizeof(float)));
            check(cudaMemset(angles, 0xff, (rows + 1) * 64 * sizeof(float)));
            project(pass != 0, skip);
            guards &= guard(qf + rows * n, n) && guard(q + rows * n / 2, n / 2) && guard(angles + rows * 64, 64);
            for (int r = 0; r < rows; r += 256) {
                const int count = std::min(256, rows - r) * n;
                check(cudaMemcpy(full.data(), qf + r * n, count * sizeof(float), cudaMemcpyDeviceToHost));
                check(cudaMemcpy(query.data(), q + r * n / 2, count / 2 * sizeof(float), cudaMemcpyDeviceToHost));
                float* ref = snapshot.data() + (r + skip) * n;
                for (int i = 0; i < count; i += 512) {
                    if (pass) {
                        for (int d = 0; d < 256; ++d)
                            guards &= std::bit_cast<uint32_t>(full[i + d]) == 0xffffffffu;
                    }
                    std::memcpy(full.data() + i, query.data() + i / 2, 256 * sizeof(float));
                }
                for (int i = 0; i < count; ++i) {
                    const auto bits = std::bit_cast<uint32_t>(full[i]);
                    if (pass < 2) hash[pass] = (hash[pass] ^ bits) * 1099511628211ull;
                    if (pass && (bits != std::bit_cast<uint32_t>(ref[i]) || !std::isfinite(full[i])))
                        ++bad[skip ? 2 : (i % 512 >= 256)];
                }
                if (!skip) std::memcpy(ref, full.data(), count * sizeof(float));
            }
        }
        Errors cpu;
        const auto check_head = [&](int r, int head) {
            ok &= cpu.sample(x.data() + r * width, w.data() + head * 512 * width, scale.data(),
                             snapshot.data() + r * n + head * 512, width, pos0 + r, image ? table.data() : nullptr, sc);
        };
        for (int r : {0, t / 2, t - 1}) check_head(r, r % heads);
        if (Q::shape_is_flash()) {
            // Check both sides of the grid's head-group boundary on the final tile.
            check_head(t - 1, heads / 2 - 1);
            check_head(t - 1, heads / 2);
        }
        ok &= guards && !bad[0] && !bad[1] && !bad[2];
        std::printf("K=%d T=%d %s%s pos=%d guards=%d differing Q/gate/shift=%zu/%zu/%zu "
                    "CPU max abs rope/norm/gate=%.5g/%.5g/%.5g max/peak=%.5g max_rel=%.5g hashes=%016llx/%016llx",
                    width, t, &sc == &yarn ? "YaRN" : "plain", image ? "+mrope" : "", pos0, (int) guards,
                    bad[0], bad[1], bad[2], cpu.rope, cpu.norm, cpu.gate,
                    std::max({cpu.rope, cpu.norm, cpu.gate}) / cpu.peak, cpu.relative,
                    (unsigned long long) hash[0], (unsigned long long) hash[1]);
        if (bench) measure(project, 2.0 * t * width * n);
        std::printf("\n");
        K::mrope_table_set(nullptr);
    }
    void* buffers[] = {input, weights, mtab, norm, angles, qf, q};
    for (void* p : buffers) check(cudaFree(p));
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
    std::printf("qsa_cutlass_parity %s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
