// MXFP4 on the CPU: the block decoder, the row kernels and a gateless expert (synthetic, no model).
//
//     mxfp4_cpu_test
//
// 1. Every scale byte and every E2M1 code against the bit-field formulas in double precision.
// 2. The multi-token row kernels against ggml's single-token dot, bit for bit, for 1..8 tokens at both row widths of
//    the expert geometry, and that dot against the plain C reference.
// 3. A product by columns against the rows', bit for bit.
// 4. A gateless expert (up, squared ReLU, down) at the real geometry against a double-precision one.
// 5. The expert pool with the down rows by columns and by rows against one thread, bit for bit.
// 6. The time of 1 and 4 tokens through one expert on one thread.
#include "qwada/ggml/ggml.h"
#include "qwada/kernels/cpu/expert_layout.hpp"
#include "qwada/kernels/cpu/mxfp4_avx2.hpp"
#include "qwada/kernels/cpu/mxfp4_cols.hpp"
#include "qwada/kernels/cpu/native_expert.hpp"
#include "qwada/kernels/cpu/pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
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

// The product by columns against the rows', over inputs of any share of zeros.
void columns(int n_in, int n_out, std::mt19937& rng) {
    const size_t rb = ggml_row_size(GGML_TYPE_MXFP4, n_in);
    auto w = random_blocks((size_t) n_out * n_in, 118, rng);
    for (size_t i = 0; i < w.size(); i += 17 * 1013) w[i] = (uint8_t) (i % 3);   // the smallest scales
    const size_t bytes = cpu::mxfp4_cols_bytes(n_in, n_out);
    std::vector<uint8_t> mem(bytes + 64);
    uint8_t* cols = mem.data() + (64 - reinterpret_cast<uintptr_t>(mem.data()) % 64) % 64;
    cpu::mxfp4_cols_pack(w.data(), rb, n_in, n_out, cols);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::vector<std::vector<uint8_t>> act(kTok, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_0, n_in)));
    const void* a[kTok];
    std::vector<float> x((size_t) n_in), ref((size_t) kTok * n_out), got((size_t) kTok * n_out);
    float *o[kTok], *g[kTok];
    for (int t = 0; t < kTok; ++t) {
        const float keep = t == 0 ? 1.f : t == 1 ? 0.f : t == 2 ? 0.02f : 0.14f;
        for (float& v : x) v = u(rng) < keep ? nd(rng) : 0.f;
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x.data(), act[t].data(), n_in);
        a[t] = act[t].data();
        o[t] = ref.data() + (size_t) t * n_out, g[t] = got.data() + (size_t) t * n_out;
    }
    cpu::mxfp4_256_rows(w.data(), rb, n_in, a, kTok, o, 0, n_out);
    cpu::mxfp4_cols_rows(cols, n_in, n_out, a, kTok, g, 0, 128);
    cpu::mxfp4_cols_rows(cols, n_in, n_out, a, kTok, g, 128, n_out);
    int differ = 0;
    for (size_t i = 0; i < ref.size(); ++i) differ += ref[i] != got[i];
    std::printf("%d x %d by columns: %d of %zu values differ from the rows'\n", n_out, n_in, differ, ref.size());
    check(differ == 0, "by columns");
    const auto time = [&](auto&& f) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) f();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20;
    };
    std::printf("  one input, a seventh nonzero, one thread, warm: rows %.0f us, columns %.0f us; all nonzero: columns %.0f us\n",
                time([&] { cpu::mxfp4_256_rows(w.data(), rb, n_in, a + 3, 1, o + 3, 0, n_out); }),
                time([&] { cpu::mxfp4_cols_rows(cols, n_in, n_out, a + 3, 1, g + 3, 0, n_out); }),
                time([&] { cpu::mxfp4_cols_rows(cols, n_in, n_out, a, 1, g, 0, n_out); }));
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

// Layers of several experts and token counts through the pool, with one claim list and with one for each L3 cache.
void pooled(std::mt19937& rng) {
    constexpr int kExperts = 40, kBlobs = 5;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, kEmbd, kFF, f, err)) return check(false, "the pool's format");
    cpu::native_fmt_gateless(f, kCap);
    const size_t cb = cpu::mxfp4_cols_bytes(kFF, kEmbd);
    std::vector<std::vector<uint8_t>> blob(kBlobs), mem(kBlobs), act(kTok, std::vector<uint8_t>(f.act_bytes));
    const uint8_t* cols[kBlobs];
    for (int b = 0; b < kBlobs; ++b) {
        blob[b] = random_blocks((size_t) kFF * kEmbd, 121, rng);
        const auto down = random_blocks((size_t) kFF * kEmbd, 118, rng);
        blob[b].insert(blob[b].end(), down.begin(), down.end());
        mem[b].resize(cb + 64);
        uint8_t* c = mem[b].data() + (64 - reinterpret_cast<uintptr_t>(mem[b].data()) % 64) % 64;
        cpu::mxfp4_cols_pack(blob[b].data() + f.down_off, f.d_row, kFF, kEmbd, c);
        cols[b] = c;
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) kEmbd), ff((size_t) kFF), want((size_t) kBlobs * kTok * kEmbd), got((size_t) kExperts * kTok * kEmbd);
    std::vector<uint8_t> h(f.h_bytes);
    for (int t = 0; t < kTok; ++t) {
        for (float& v : x) v = nd(rng);
        cpu::native_quant_act(f, x.data(), act[t].data());
        for (int b = 0; b < kBlobs; ++b) {
            const void *a1[1] = {act[t].data()}, *h1[1] = {h.data()};
            float *f1[1] = {ff.data()}, *o1[1] = {want.data() + ((size_t) b * kTok + t) * kEmbd};
            cpu::native_gu_rows(f, blob[b].data(), a1, 1, f1, 0, kFF);
            cpu::native_quant_h(f, ff.data(), h.data());
            cpu::native_down_rows(f, blob[b].data(), h1, 1, o1, 0, kEmbd);
        }
    }
    const int workers = std::max(1, std::min(15, (int) std::thread::hardware_concurrency() - 1));
    int differ[2] = {};
    for (const bool l3 : {false, true}) {
        cpu::ExpertPool pool(workers, cpu::PoolAffinity::All, l3);
        for (const int n : {1, 2, 3, 7, 8, 17, kExperts})
            for (const int active : {1, workers})
                for (const bool by_cols : {false, true}) {
                    std::vector<cpu::ExpertJobMulti> jobs((size_t) n);
                    std::fill(got.begin(), got.end(), -1.2345e30f);
                    for (int e = 0; e < n; ++e) {
                        cpu::ExpertJobMulti& j = jobs[(size_t) e];
                        j.blob = blob[e % kBlobs].data();
                        if (by_cols) j.down_cols = cols[e % kBlobs];
                        j.nt = 1 + (e * 3 + n) % kTok;
                        for (int t = 0; t < j.nt; ++t) j.nact[t] = act[t].data(), j.out[t] = got.data() + ((size_t) e * kTok + t) * kEmbd;
                    }
                    pool.set_active_workers(active);
                    pool.run_split_multi_native(f, jobs.data(), n);
                    for (int e = 0; e < n; ++e)
                        differ[by_cols] += std::memcmp(got.data() + (size_t) e * kTok * kEmbd, want.data() + (size_t) (e % kBlobs) * kTok * kEmbd,
                                                       (size_t) jobs[(size_t) e].nt * kEmbd * sizeof(float)) != 0;
                }
    }
    check(differ[0] == 0, "the pool, down by rows");
    check(differ[1] == 0, "the pool, down by columns");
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
    columns(kFF, kEmbd, rng);
    columns(128, 256, rng);
    expert(rng);
    pooled(rng);
    std::printf("mxfp4_cpu_test: %d failures\n", failures);
    return failures ? 1 : 0;
}
