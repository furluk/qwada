// MXFP4 on the CPU: the block decoder, the row kernels and a gateless expert (synthetic, no model).
//
//     mxfp4_cpu_test
//
// 1. Every scale byte and every E2M1 code against the bit-field formulas in double precision.
// 2. The multi-token row kernels against ggml's single-token dot, bit for bit, for 1..8 tokens at both row widths of
//    the expert geometry, and that dot against the plain C reference.
// 3. A gateless expert (up, squared ReLU, down) at the real geometry against a double-precision one.
// 4. The time of 1 and 4 tokens through one expert on one thread.
#include "qwada/ggml/ggml.h"
#include "qwada/kernels/cpu/expert_layout.hpp"
#include "qwada/kernels/cpu/mxfp4_avx2.hpp"
#include "qwada/kernels/cpu/native_expert.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace cpu = qwada::kernels::cpu;

namespace {

constexpr int kEmbd = 768, kFF = 4096, kTok = 8;
constexpr float kCap = 30.0f;
int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s: %s\n", ok ? "ok" : "FAIL", what);
    failures += !ok;
}

double spec_e2m1(int c) {
    const int s = (c >> 3) & 1, e = (c >> 1) & 3, m = c & 1;
    const double v = e == 0 ? m * 0.5 : (1.0 + m / 2.0) * std::ldexp(1.0, e - 1);
    return s ? -v : v;
}

// Random codes, scales within a few powers of two of each other.
std::vector<uint8_t> random_blocks(size_t values, int scale, std::mt19937& rng) {
    std::vector<uint8_t> b(values / 32 * 17);
    for (size_t i = 0; i < b.size(); ++i) b[i] = i % 17 == 0 ? (uint8_t) (scale + rng() % 5) : (uint8_t) rng();
    return b;
}

void decoder() {
    bool ok = true;
    for (int e = 0; e < 255; ++e) {
        uint8_t b[17];
        b[0] = (uint8_t) e;
        for (int j = 0; j < 16; ++j) b[1 + j] = (uint8_t) (j | (15 - j) << 4);
        float v[32];
        ggml_get_type_traits(GGML_TYPE_MXFP4)->to_float(b, v, 32);
        for (int j = 0; j < 16; ++j) {
            ok = ok && v[j] == (float) (spec_e2m1(j) * std::ldexp(1.0, e - 127));
            ok = ok && v[j + 16] == (float) (spec_e2m1(15 - j) * std::ldexp(1.0, e - 127));
        }
    }
    check(ok, "decoder: 255 scales x 16 codes equal the format's definition");
}

void rows(int n, std::mt19937& rng) {
    constexpr int R = 37;
    const size_t rb = ggml_row_size(GGML_TYPE_MXFP4, n);
    const auto w = random_blocks((size_t) R * n, 118, rng);
    const auto* tr = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
    const auto* q8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::vector<uint8_t>> act(kTok, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_0, n)));
    const void* a[kTok];
    std::vector<float> x((size_t) n), ref((size_t) kTok * R), got((size_t) kTok * R);
    double worst = 0;
    for (int t = 0; t < kTok; ++t) {
        for (float& v : x) v = nd(rng);
        q8->from_float(x.data(), act[t].data(), n);
        a[t] = act[t].data();
        for (int r = 0; r < R; ++r) {
            float plain;
            tr->vec_dot(n, &ref[(size_t) t * R + r], 0, w.data() + (size_t) r * rb, 0, a[t], 0, 1);
            ggml_vec_dot_mxfp4_q8_0_ref(n, &plain, w.data() + (size_t) r * rb, a[t]);
            worst = std::fmax(worst, std::fabs((double) plain - ref[(size_t) t * R + r]) / (std::fabs(plain) + 1e-2));
        }
    }
    std::printf("width %d: ggml's AVX dot against plain C, largest relative difference %.1e\n", n, worst);
    check(worst < 1e-4, "ggml's dot");
    using Rows = void (*)(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int);
    const auto same = [&](Rows f, const char* name) {
        int differ = 0;
        for (int nt = 1; nt <= kTok; ++nt) {
            float* o[kTok];
            for (int t = 0; t < nt; ++t) o[t] = got.data() + (size_t) t * R;
            std::fill(got.begin(), got.end(), -1.f);
            f(w.data(), rb, n, a, nt, o, 0, 20);   // two calls: an even and an odd row count
            f(w.data(), rb, n, a, nt, o, 20, R);
            for (int t = 0; t < nt; ++t) differ += std::memcmp(o[t], ref.data() + (size_t) t * R, R * sizeof(float)) != 0;
        }
        std::printf("width %d, %s: %d of 36 token rows differ\n", n, name, differ);
        check(differ == 0, name);
    };
    same(cpu::mxfp4_256_rows_base, "AVX2 rows");
    if (cpu::cpu_avxvnni_ok()) same(cpu::mxfp4_256_rows_vnni, "AVX-VNNI rows");
}

void expert(std::mt19937& rng) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, kEmbd, kFF, f, err)) {
        std::printf("%s\n", err.c_str());
        check(false, "the expert's format");
        return;
    }
    cpu::native_fmt_gateless(f, kCap);
    auto blob = random_blocks((size_t) kFF * kEmbd, 121, rng);
    const auto down = random_blocks((size_t) kFF * kEmbd, 118, rng);
    check(f.down_off == blob.size() && f.bytes == 2 * blob.size(), "blob layout: up then down");
    blob.insert(blob.end(), down.begin(), down.end());
    std::vector<float> U((size_t) kFF * kEmbd), D((size_t) kFF * kEmbd);
    ggml_get_type_traits(GGML_TYPE_MXFP4)->to_float(blob.data(), U.data(), (int64_t) U.size());
    ggml_get_type_traits(GGML_TYPE_MXFP4)->to_float(blob.data() + f.down_off, D.data(), (int64_t) D.size());

    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) kTok * kEmbd), ff((size_t) kTok * kFF), out((size_t) kTok * kEmbd);
    for (float& v : x) v = nd(rng);
    std::vector<std::vector<uint8_t>> act(kTok, std::vector<uint8_t>(f.act_bytes)), hq(kTok, std::vector<uint8_t>(f.h_bytes));
    const void *a[kTok], *h[kTok];
    float *fp[kTok], *op[kTok];
    for (int t = 0; t < kTok; ++t) {
        cpu::native_quant_act(f, x.data() + (size_t) t * kEmbd, act[t].data());
        a[t] = act[t].data();
        h[t] = hq[t].data();
        fp[t] = ff.data() + (size_t) t * kFF;
        op[t] = out.data() + (size_t) t * kEmbd;
    }
    const auto run = [&](int nt) {
        cpu::native_gu_rows(f, blob.data(), a, nt, fp, 0, kFF);
        for (int t = 0; t < nt; ++t) cpu::native_quant_h(f, fp[t], hq[t].data());
        cpu::native_down_rows(f, blob.data(), h, nt, op, 0, kEmbd);
    };
    run(kTok);
    double num = 0, den = 0;
    for (int t = 0; t < kTok; ++t) {
        std::vector<double> m(kFF);
        for (int r = 0; r < kFF; ++r) {
            double s = 0;
            for (int i = 0; i < kEmbd; ++i) s += (double) U[(size_t) r * kEmbd + i] * x[(size_t) t * kEmbd + i];
            s = std::fmax(kCap * std::tanh(s / kCap), 0.0);
            m[r] = s * s;
        }
        for (int r = 0; r < kEmbd; ++r) {
            double s = 0;
            for (int i = 0; i < kFF; ++i) s += (double) D[(size_t) r * kFF + i] * m[i];
            num += std::fabs(s - op[t][r]);
            den += std::fabs(s);
        }
    }
    std::printf("gateless expert %d -> %d -> %d: relative difference %.2e (8-bit activations)\n", kEmbd, kFF, kEmbd, num / den);
    check(num / den < 2e-2, "gateless expert");
    const std::vector<float> many = out;
    bool same = true;
    for (int t = 0; t < kTok; ++t) {
        const void *a1[1] = {a[t]}, *h1[1] = {h[t]};
        float *f1[1] = {fp[t]}, *o1[1] = {op[t]};
        cpu::native_gu_rows(f, blob.data(), a1, 1, f1, 0, kFF);
        cpu::native_quant_h(f, fp[t], hq[t].data());
        cpu::native_down_rows(f, blob.data(), h1, 1, o1, 0, kEmbd);
    }
    same = std::memcmp(many.data(), out.data(), many.size() * sizeof(float)) == 0;
    check(same, "a token's result does not depend on the tokens beside it");
    for (const int nt : {1, 4}) {
        run(nt);
        constexpr int it = 40;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < it; ++i) run(nt);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / it;
        std::printf("bench: %d token(s), one thread, weights in cache: %.0f us an expert (%.1f GB/s of weights)\n", nt, us,
                    (double) f.bytes / us / 1e3);
    }
}

}  // namespace

int main() {
    if (!cpu::cpu_avx2_ok()) {
        std::printf("no AVX2: skipped\n");
        return 77;
    }
    std::mt19937 rng(5);
    decoder();
    rows(kEmbd, rng);
    rows(kFF, rng);
    expert(rng);
    std::printf("mxfp4_cpu_test: %d failures\n", failures);
    return failures ? 1 : 0;
}
