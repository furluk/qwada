// MXFP4 on the CPU: the block decoder, the row kernels and a gateless expert (synthetic, no model).
//
//     mxfp4_cpu_test
//
// 1. Every scale byte and every E2M1 code against the bit-field formulas in double precision.
// 2. The multi-token row kernels against ggml's single-token dot, bit for bit, for 1..8 tokens at both row widths of
//    the expert geometry, from any row to any other, and that dot against the plain C reference.
// 3. A product by columns against double precision, and in parts against whole, bit for bit.
// 4. A gateless expert (up, squared ReLU, down) at the real geometry against a double-precision one.
// 5. The expert pool with the down rows by columns and by rows against one thread, bit for bit, also with some experts' hidden
//    values handed over while the batch runs.
// 6. The time of 1, 4 and 8 tokens through one expert on one thread.
#include "../mxfp4_layouts.hpp"
#include "qwada/ggml/ggml.h"
#include "qwada/kernels/cpu/expert_layout.hpp"
#include "qwada/kernels/cpu/mxfp4_avx2.hpp"
#include "qwada/kernels/cpu/mxfp4_cols.hpp"
#include "qwada/kernels/cpu/native_expert.hpp"
#include "qwada/kernels/cpu/pool.hpp"

#include <algorithm>
#include <atomic>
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
    constexpr int R = 96;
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
    std::vector<uint8_t> units(w.size()), plain(w.size());
    cpu::mxfp4_units_pack(w.data(), n, R, units.data());
    qwada::test::mxfp4_in_units(w.data(), n, R, plain.data());
    check(units == plain, "in units, the layout value by value");
    using Rows = void (*)(const uint8_t*, int, const void* const*, int, float* const*, int, int);
    const auto same = [&](Rows f, const char* name) {
        int differ = 0;
        for (int nt = 1; nt <= kTok; ++nt) {
            float* o[kTok];
            for (int t = 0; t < nt; ++t) o[t] = got.data() + (size_t) t * R;
            std::fill(got.begin(), got.end(), -1.f);
            f(units.data(), n, a, nt, o, 0, 20);   // within a unit, an odd count over the units' borders, a single row, the rest
            f(units.data(), n, a, nt, o, 20, 71);
            f(units.data(), n, a, nt, o, 71, 72);
            f(units.data(), n, a, nt, o, 72, R);
            for (int t = 0; t < nt; ++t) differ += std::memcmp(o[t], ref.data() + (size_t) t * R, R * sizeof(float)) != 0;
        }
        std::printf("width %d, %s: %d of 36 token rows differ\n", n, name, differ);
        check(differ == 0, name);
    };
    same(cpu::mxfp4_units_rows_base, "AVX2 rows");
    if (cpu::cpu_avxvnni_ok()) same(cpu::mxfp4_units_rows_vnni, "AVX-VNNI rows");
}

// The product by columns over inputs of any share of zeros and of the largest values.
void columns(int n_in, int n_out, std::mt19937& rng) {
    const size_t rb = ggml_row_size(GGML_TYPE_MXFP4, n_in);
    auto w = random_blocks((size_t) n_out * n_in, 118, rng);
    for (size_t i = 0; i < w.size(); i += 17 * 1013) w[i] = (uint8_t) (i % 3);   // the smallest scales
    for (size_t i = 0; i < 2 * rb; ++i)   // two rows of the largest codes
        if (i % 17) w[i] = i < rb ? 0x77 : 0xff;
    std::vector<uint8_t> units(w.size());
    cpu::mxfp4_units_pack(w.data(), n_in, n_out, units.data());
    const size_t bytes = cpu::mxfp4_cols_bytes(n_in, n_out);
    std::vector<uint8_t> mem(bytes + 64);
    uint8_t* cols = mem.data() + (64 - reinterpret_cast<uintptr_t>(mem.data()) % 64) % 64;
    cpu::mxfp4_cols_pack(w.data(), rb, n_in, n_out, cols);
    std::vector<uint8_t> plain(bytes);
    qwada::test::mxfp4_by_columns(w.data(), n_in, n_out, plain.data());
    check(std::memcmp(cols, plain.data(), bytes) == 0, "by columns, the layout value by value");
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::vector<std::vector<uint8_t>> act(kTok, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_0, n_in)));
    const void* a[kTok];
    std::vector<float> x((size_t) n_in), ref((size_t) kTok * n_out), got((size_t) kTok * n_out);
    float *o[kTok], *g[kTok];
    for (int t = 0; t < kTok; ++t) {
        const float keep = t == 0 ? 1.f : t == 1 ? 0.f : t == 2 ? 0.02f : 0.14f;
        for (float& v : x) v = t == 4 ? 1.f : u(rng) < keep ? nd(rng) : 0.f;
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x.data(), act[t].data(), n_in);
        a[t] = act[t].data();
        o[t] = ref.data() + (size_t) t * n_out, g[t] = got.data() + (size_t) t * n_out;
    }
    cpu::mxfp4_units_rows(units.data(), n_in, a, kTok, o, 0, n_out);
    cpu::mxfp4_cols_rows(cols, n_in, n_out, a, kTok, g);
    std::vector<float> W((size_t) n_out * n_in), A((size_t) n_in);
    ggml_get_type_traits(GGML_TYPE_MXFP4)->to_float(w.data(), W.data(), (int64_t) W.size());
    double by_cols = 0, by_rows = 0;
    for (int t = 0; t < kTok; ++t) {
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(act[t].data(), A.data(), n_in);
        for (int r = 0; r < n_out; ++r) {
            double s = 0, size = 0;
            for (int i = 0; i < n_in; ++i) {
                const double v = (double) W[(size_t) r * n_in + i] * A[(size_t) i];
                s += v, size += std::fabs(v);
            }
            by_cols = std::fmax(by_cols, std::fabs(g[t][r] - s) / (size + 1e-30));
            by_rows = std::fmax(by_rows, std::fabs(o[t][r] - s) / (size + 1e-30));
        }
    }
    std::printf("%d x %d: largest error, relative to the terms' sizes: by columns %.1e, by rows %.1e\n", n_out, n_in, by_cols, by_rows);
    check(by_cols < 1e-6, "by columns");
    std::vector<float> mem_acc((size_t) cpu::kMxfp4ColsParts * n_out + 16), sum((size_t) n_out);
    float* acc = mem_acc.data() + (64 - reinterpret_cast<uintptr_t>(mem_acc.data()) % 64) % 64 / sizeof(float);
    bool same = true;
    for (int t = 0; t < kTok; ++t) {
        for (int p = cpu::kMxfp4ColsParts - 1; p >= 0; --p) cpu::mxfp4_cols_part(cols, n_in, n_out, a[t], p, acc + (size_t) p * n_out);
        cpu::mxfp4_cols_sum(acc, n_out, sum.data());
        same = same && std::memcmp(sum.data(), g[t], (size_t) n_out * sizeof(float)) == 0;
    }
    check(same, "by columns, the parts in another order");
    const auto time = [&](auto&& f) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) f();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20;
    };
    std::printf("  one input, a seventh nonzero, one thread, warm: rows %.0f us, columns %.0f us; all nonzero: columns %.0f us\n",
                time([&] { cpu::mxfp4_units_rows(units.data(), n_in, a + 3, 1, o + 3, 0, n_out); }),
                time([&] { cpu::mxfp4_cols_rows(cols, n_in, n_out, a + 3, 1, g + 3); }),
                time([&] { cpu::mxfp4_cols_rows(cols, n_in, n_out, a, 1, g); }));
}

void up_in_units(std::vector<uint8_t>& blob) {
    const std::vector<uint8_t> rows = blob;
    cpu::mxfp4_units_pack(rows.data(), kEmbd, kFF, blob.data());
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

    up_in_units(blob);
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
    std::vector<uint8_t> cols(cpu::mxfp4_cols_bytes(kFF, kEmbd));
    cpu::mxfp4_cols_pack(blob.data() + f.down_off, f.d_row, kFF, kEmbd, cols.data());
    const auto both = [&](int nt) {
        cpu::native_gu_rows(f, blob.data(), a, nt, fp, 0, kFF);
        for (int t = 0; t < nt; ++t) cpu::native_quant_h(f, fp[t], hq[t].data());
        cpu::mxfp4_cols_rows(cols.data(), kFF, kEmbd, h, nt, op);
    };
    for (const int nt : {1, 4, 8}) {
        both(nt);
        constexpr int it = 40;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < it; ++i) both(nt);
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
        up_in_units(blob[b]);
        const auto down = random_blocks((size_t) kFF * kEmbd, 118, rng);
        blob[b].insert(blob[b].end(), down.begin(), down.end());
        mem[b].resize(cb + 64);
        uint8_t* c = mem[b].data() + (64 - reinterpret_cast<uintptr_t>(mem[b].data()) % 64) % 64;
        cpu::mxfp4_cols_pack(blob[b].data() + f.down_off, f.d_row, kFF, kEmbd, c);
        cols[b] = c;
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) kEmbd), ff((size_t) kFF), want[2], got((size_t) kExperts * kTok * kEmbd);
    for (auto& w : want) w.resize((size_t) kBlobs * kTok * kEmbd);
    std::vector<uint8_t> h((size_t) kBlobs * kTok * f.h_bytes), late(h.size());
    const auto at = [&](std::vector<uint8_t>& v, int b, int t) { return v.data() + ((size_t) b * kTok + t) * f.h_bytes; };
    for (int t = 0; t < kTok; ++t) {
        for (float& v : x) v = nd(rng);
        cpu::native_quant_act(f, x.data(), act[t].data());
        for (int b = 0; b < kBlobs; ++b) {
            const void *a1[1] = {act[t].data()}, *h1[1] = {at(h, b, t)};
            float *f1[1] = {ff.data()}, *o1[1] = {want[0].data() + ((size_t) b * kTok + t) * kEmbd}, *o2[1] = {want[1].data() + ((size_t) b * kTok + t) * kEmbd};
            cpu::native_gu_rows(f, blob[b].data(), a1, 1, f1, 0, kFF);
            cpu::native_quant_h(f, ff.data(), at(h, b, t));
            cpu::native_down_rows(f, blob[b].data(), h1, 1, o1, 0, kEmbd);
            cpu::mxfp4_cols_rows(cols[b], kFF, kEmbd, h1, 1, o2);
        }
    }
    const int workers = std::max(1, std::min(15, (int) std::thread::hardware_concurrency() - 1));
    int differ[2] = {}, handed = 0, given_up = 0;
    struct Hand {
        std::vector<uint8_t>*from, *to;
        std::atomic<int> state{0};
    } hand;
    hand.from = &h, hand.to = &late;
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
                    const auto wrong = [&](int e) {
                        return std::memcmp(got.data() + (size_t) e * kTok * kEmbd, want[by_cols].data() + (size_t) (e % kBlobs) * kTok * kEmbd,
                                           (size_t) jobs[(size_t) e].nt * kEmbd * sizeof(float)) != 0;
                    };
                    for (int e = 0; e < n; ++e) differ[by_cols] += wrong(e);
                    // the last experts' hidden values come from elsewhere, once the first thread asks for them
                    for (int e = n / 3; e < n; ++e)
                        for (int t = 0; t < jobs[(size_t) e].nt; ++t) jobs[(size_t) e].hidden[t] = at(late, e % kBlobs, t);
                    std::fill(got.begin(), got.end(), -1.2345e30f);
                    std::fill(late.begin(), late.end(), (uint8_t) 0x5a);
                    hand.state = 0;
                    pool.run_split_multi_native(f, jobs.data(), n, false, {[](void* ctx) {
                        Hand& x = *static_cast<Hand*>(ctx);
                        if (int none = 0; x.state.compare_exchange_strong(none, 1)) *x.to = *x.from, x.state = 2;
                        while (x.state != 2) std::this_thread::yield();
                        return true;
                    }, &hand});
                    for (int e = 0; e < n; ++e) handed += wrong(e);
                    std::fill(got.begin(), got.end(), -1.2345e30f);
                    pool.run_split_multi_native(f, jobs.data(), n, false, {[](void*) { return false; }, nullptr});
                    for (int e = 0; e < n; ++e) given_up += e < n / 3 ? wrong(e) : got[(size_t) e * kTok * kEmbd] != -1.2345e30f;
                }
    }
    check(differ[0] == 0, "the pool, down by rows");
    check(differ[1] == 0, "the pool, down by columns");
    check(handed == 0, "the pool, hidden values handed over");
    check(given_up == 0, "the pool, hidden values given up: those outputs as they were");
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
    columns(256, 256, rng);
    expert(rng);
    pooled(rng);
    std::printf("mxfp4_cpu_test: %d failures\n", failures);
    return failures ? 1 : 0;
}
