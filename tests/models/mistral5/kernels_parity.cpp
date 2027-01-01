// The Mistral 5 kernels against plain CPU references, at the model's shapes (GPU, synthetic, no model):
//
//     mistral5_kernels_parity [--exclusive-cuda] [--bench]
//
// The wide residual's step, the DeltaProduct (convolution, recurrence, gated norm), the sparse attention (cache rows,
// indexer keys, scores, top-k, attention) and the glue in double precision; a window's rows bitwise equal to the same rows
// alone; q8_1 codes left by a kernel bitwise those of native_quantize_q8_1; the hand-off of experts off the card with a
// host thread; the image encoder's steps. --bench: the time of each at 1 and 16 rows.
#include "../../exclusive_cuda.hpp"

#include "qwada/kernels/elementwise.hpp"
#include "qwada/kernels/native_mmvq.hpp"
#include "models/mistral5/kernels/fused_products.hpp"
#include "qwada/models/mistral5/kernels.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace qwada::models::mistral5;

namespace {

constexpr int W = 3072, R = kRows;
int failures = 0;
bool timed = false;
cudaStream_t stream = nullptr;

void check(bool ok, const std::string& what) {
    std::printf("  %-90s %s\n", what.c_str(), ok ? "PASS" : "FAIL");
    failures += !ok;
}
void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "mistral5_kernels_parity: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count) : n(std::max<size_t>(count, 1)) {
        ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
        ck(cudaMemset(p, 0, n * sizeof(T)), "memset");
    }
    explicit Dev(const std::vector<T>& h) : Dev(h.size()) { set(h); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void set(const std::vector<T>& h) { ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload"); }
    std::vector<T> host() const {
        std::vector<T> h(n);
        ck(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return h;
    }
};
template <class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}
/// q8_1 blocks of the same values from two kernels: scale and sum equal, and codes that differ by one at most where a value
/// lies between two of them (the kernels divide with different rounding).
bool same_codes(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() != b.size()) return false;
    size_t off = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const int d = (int) (int8_t) a[i] - (int) (int8_t) b[i];
        if (d != 0 && (i % 36 < 4 || std::abs(d) > 1)) return false;
        off += d != 0;
    }
    return off * 5000 <= a.size();
}
std::vector<float> normals(size_t n, float sd, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, sd);
    std::vector<float> v(n);
    for (float& f : v) f = nd(rng);
    return v;
}
float bf16(uint16_t v) {
    const uint32_t u = (uint32_t) v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
float fp16(uint16_t v) {
    const int e = v >> 10 & 31, m = v & 1023;
    const float f = e ? std::ldexp((float) (1024 + m), e - 25) : std::ldexp((float) m, -24);
    return v >> 15 ? -f : f;
}
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
struct Err {
    double num = 0, den = 0;
    void add(double got, double want) { num += (got - want) * (got - want), den += want * want; }
    double rel() const { return den > 0 ? std::sqrt(num / den) : num; }
};
std::string sci(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.2e", v);
    return b;
}
void bench(const char* what, const std::function<void(int)>& call) {
    if (!timed) return;
    std::printf("    %-24s", what);
    for (int rows : {1, 4, R}) {
        std::vector<double> t;
        cudaEvent_t a, b;
        cudaEventCreate(&a), cudaEventCreate(&b);
        for (int i = 0; i < 25; ++i) {
            cudaEventRecord(a, stream);
            for (int j = 0; j < 8; ++j) call(rows);
            cudaEventRecord(b, stream);
            cudaEventSynchronize(b);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            if (i >= 5) t.push_back(ms * 125.0);
        }
        cudaEventDestroy(a), cudaEventDestroy(b);
        std::nth_element(t.begin(), t.begin() + t.size() / 2, t.end());
        std::printf("  %2d rows %7.1f us", rows, t[t.size() / 2]);
    }
    std::printf("\n");
}
double median_us(const std::function<void()>& call) {
    std::vector<double> t;
    cudaEvent_t a, b;
    cudaEventCreate(&a), cudaEventCreate(&b);
    for (int i = 0; i < 9; ++i) {
        cudaEventRecord(a, stream);
        call();
        cudaEventRecord(b, stream);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        if (i >= 2) t.push_back(ms * 1000.0);
    }
    cudaEventDestroy(a), cudaEventDestroy(b);
    std::nth_element(t.begin(), t.begin() + t.size() / 2, t.end());
    return t[t.size() / 2];
}
template <class T>
std::vector<T> tile(const std::vector<T>& v, int times) {
    std::vector<T> o;
    for (int i = 0; i < times; ++i) o.insert(o.end(), v.begin(), v.end());
    return o;
}
std::vector<uint8_t> q8_1(const Dev<float>& x, int n, int rows) {
    Dev<uint8_t> q((size_t) rows * n / 32 * 36);
    for (int r = 0; r < rows; r += 8)
        qwada::kernels::native_quantize_q8_1(x.p + (size_t) r * n, q.p + (size_t) r * n / 32 * 36, n, std::min(8, rows - r), stream);
    return q.host();
}

// ---- the wide residual and the glue
void residual() {
    const auto s0 = normals((size_t) R * kStreams * W, 2.f, 1), u = normals((size_t) R * W, 1.f, 2), u2 = normals((size_t) R * W, 1.f, 3);
    const auto g = normals(12, 1.f, 4), n0 = normals(W, 1.f, 5), n1 = normals(W, 1.f, 6);
    Dev<float> ds(s0), du(u), du2(u2), dg(g), dn0(n0), dn1(n1), o0((size_t) R * W), o1((size_t) R * W);
    Dev<uint8_t> q1((size_t) R * W / 32 * 36);
    const auto reads = [&](int r) {
        return std::array<StreamRead, 2>{StreamRead{dg.p + 6, dn0.p, o0.p + (size_t) r * W, nullptr},
                                         StreamRead{dg.p + 9, dn1.p, o1.p + (size_t) r * W, q1.p + (size_t) r * W / 32 * 36}};
    };
    stream_step(ds.p, du.p, du2.p, dg.p, dg.p + 3, 0.1f, reads(0).data(), 2, 1e-5f, R, W, stream);
    const auto s1 = ds.host(), a0 = o0.host(), a1 = o1.host();
    const auto qa = q1.host();
    Err es, eo;
    for (int r = 0; r < R; ++r) {
        std::vector<double> t0(W), t1(W);
        double ss0 = 0, ss1 = 0;
        for (int i = 0; i < W; ++i)
            for (int s = 0; s < kStreams; ++s) {
                const size_t at = ((size_t) r * kStreams + s) * W + i;
                const double v = s0[at] * (1.0 - 0.1 * sigmoid(-g[3 + s])) +
                                 2.0 * sigmoid(g[s]) * ((double) u[(size_t) r * W + i] + u2[(size_t) r * W + i]);
                es.add(s1[at], v);
                t0[i] += sigmoid(g[6 + s]) * v, t1[i] += sigmoid(g[9 + s]) * v;
            }
        for (int i = 0; i < W; ++i) ss0 += t0[i] * t0[i], ss1 += t1[i] * t1[i];
        for (int i = 0; i < W; ++i) {
            eo.add(a0[(size_t) r * W + i], t0[i] / std::sqrt(ss0 / W + 1e-5) * n0[i]);
            eo.add(a1[(size_t) r * W + i], t1[i] / std::sqrt(ss1 / W + 1e-5) * n1[i]);
        }
    }
    check(es.rel() < 1e-6 && eo.rel() < 1e-6, "stream_step: write " + sci(es.rel()) + ", reads " + sci(eo.rel()));
    check(same_codes(qa, q8_1(o1, W, R)), "stream_step: the q8_1 codes of a read");
    ds.set(s0);
    for (int r = 0; r < R; ++r) {
        const auto rd = reads(r);
        stream_step(ds.p + (size_t) r * kStreams * W, du.p + (size_t) r * W, du2.p + (size_t) r * W, dg.p, dg.p + 3, 0.1f, rd.data(), 2, 1e-5f, 1, W, stream);
    }
    check(same(ds.host(), s1) && same(o0.host(), a0) && same(o1.host(), a1) && same(q1.host(), qa), "stream_step: rows alone, the window's bits");
    {   // the reads in BF16, with and without what the rounding left, against the floats rounded
        Dev<uint16_t> h0((size_t) R * W), h1((size_t) R * W), l1((size_t) R * W), want((size_t) R * W), rest((size_t) R * W);
        ds.set(s0);
        auto rd = reads(0);
        rd[0].out = nullptr, rd[0].halves = {h0.p, nullptr};
        rd[1].out = nullptr, rd[1].out_q = nullptr, rd[1].halves = {h1.p, l1.p};
        stream_step(ds.p, du.p, du2.p, dg.p, dg.p + 3, 0.1f, rd.data(), 2, 1e-5f, R, W, stream);
        qwada::kernels::f32_to_bf16_bulk(o0.p, want.p, (int64_t) R * W, stream);
        bool ok = same(ds.host(), s1) && h0.host() == want.host();
        to_halves(o1.p, {want.p, rest.p}, (int64_t) R * W, stream);
        check(ok && h1.host() == want.host() && l1.host() == rest.host(), "stream_step: the reads in BF16");
    }
    bench("stream_step", [&](int n) { stream_step(ds.p, du.p, du2.p, dg.p, dg.p + 3, 0.1f, reads(0).data(), 2, 1e-5f, n, W, stream); });

    Dev<float> y((size_t) R * W);
    Dev<uint8_t> yq((size_t) R * W / 32 * 36);
    relu2_q8_1(ds.p, y.p, yq.p, (int64_t) R * W, 16.f, stream);
    const auto x = ds.host(), yh = y.host();
    Err er;
    for (size_t i = 0; i < yh.size(); ++i) {
        const double v = std::max(16.0 * std::tanh(x[i] / 16.0), 0.0);
        er.add(yh[i], v * v);
    }
    check(er.rel() < 1e-6 && same_codes(yq.host(), q8_1(y, W, R)), "relu2_q8_1: " + sci(er.rel()) + " and its codes");
    Dev<uint16_t> yb((size_t) R * W), xh((size_t) R * W), xl((size_t) R * W);
    relu2_bf16(ds.p, yb.p, (int64_t) R * W, 16.f, stream);
    to_halves(ds.p, {xh.p, xl.p}, (int64_t) R * W, stream);
    Dev<uint16_t> alone((size_t) R * W);
    qwada::kernels::f32_to_bf16_bulk(ds.p, alone.p, (int64_t) R * W, stream);
    const auto bh = yb.host(), hh = xh.host(), xlh = xl.host();
    double wb = 0, ws = 0;
    for (size_t i = 0; i < bh.size(); ++i) {
        if (yh[i] > 1e-30f) wb = std::max(wb, std::fabs((double) bf16(bh[i]) - yh[i]) / yh[i]);
        else wb = std::max(wb, (double) std::fabs(bf16(bh[i])));
        if (x[i] != 0) ws = std::max(ws, std::fabs((double) bf16(hh[i]) + bf16(xlh[i]) - x[i]) / std::fabs(x[i]));
    }
    check(wb <= 1.0 / 256 && ws <= 1.0 / 65536 && hh == alone.host(), "relu2_bf16 " + sci(wb) + ", two BF16 halves " + sci(ws));
    if (timed) {
        constexpr int64_t N = (int64_t) 4096 * W;
        Dev<float> big((size_t) N);
        Dev<uint16_t> o((size_t) N), rest((size_t) N);
        std::printf("    %lld values: relu2_bf16 %.1f us", (long long) N, median_us([&] { relu2_bf16(big.p, o.p, N, 16.f, stream); }));
        std::printf(", to_halves %.1f us\n", median_us([&] { to_halves(big.p, {o.p, rest.p}, N, stream); }));
    }

    const int K = 10, L = 768;
    const auto e = normals((size_t) R * K * L, 1.f, 7), w = normals((size_t) R * K, 1.f, 8), nl = normals(L, 1.f, 9);
    Dev<float> de(e), dw(w), dnl(nl), lo((size_t) R * L), cat((size_t) R * 2 * W);
    latent_combine(de.p, dw.p, R, K, L, dnl.p, 1e-5f, lo.p, {}, stream);
    mtp_concat(du.p, du2.p, dn0.p, dn1.p, 1e-5f, R, W, cat.p, stream);
    const auto lh = lo.host(), ch = cat.host();
    Err el, ec;
    for (int r = 0; r < R; ++r) {
        std::vector<double> t(L);
        double ss = 0, su = 0, sv = 0;
        for (int i = 0; i < L; ++i) {
            for (int j = 0; j < K; ++j) t[i] += (double) w[(size_t) r * K + j] * e[((size_t) r * K + j) * L + i];
            ss += t[i] * t[i];
        }
        for (int i = 0; i < L; ++i) el.add(lh[(size_t) r * L + i], t[i] / std::sqrt(ss / L + 1e-5) * nl[i]);
        const float *a = u.data() + (size_t) r * W, *b = u2.data() + (size_t) r * W;
        for (int i = 0; i < W; ++i) su += (double) a[i] * a[i], sv += (double) b[i] * b[i];
        for (int i = 0; i < W; ++i) {
            ec.add(ch[(size_t) r * 2 * W + i], a[i] / std::sqrt(su / W + 1e-5) * n0[i]);
            ec.add(ch[((size_t) r * 2 + 1) * W + i], b[i] / std::sqrt(sv / W + 1e-5) * n1[i]);
        }
    }
    {
        Dev<uint16_t> h((size_t) R * L), l((size_t) R * L), wh((size_t) R * L), wl((size_t) R * L);
        latent_combine(de.p, dw.p, R, K, L, dnl.p, 1e-5f, nullptr, {h.p, l.p}, stream);
        to_halves(lo.p, {wh.p, wl.p}, (int64_t) R * L, stream);
        check(h.host() == wh.host() && l.host() == wl.host(), "latent_combine: in BF16");
    }
    check(el.rel() < 1e-6 && ec.rel() < 1e-6, "latent_combine " + sci(el.rel()) + ", mtp_concat " + sci(ec.rel()));
    {   // the same states picked by a list
        std::vector<int32_t> back((size_t) R);
        std::vector<float> turned((size_t) R * W);
        const auto h = du2.host();
        for (int r = 0; r < R; ++r) {
            back[(size_t) r] = R - 1 - r;
            std::copy_n(h.begin() + (std::ptrdiff_t) r * W, W, turned.begin() + (std::ptrdiff_t) (R - 1 - r) * W);
        }
        const Dev<float> dh(turned);
        const Dev<int32_t> db(back);
        mtp_concat(du.p, dh.p, dn0.p, dn1.p, 1e-5f, R, W, cat.p, stream, db.p);
        check(same(ch, cat.host()), "mtp_concat: listed states, the same bits");
    }
    bench("latent_combine", [&](int n) { latent_combine(de.p, dw.p, n, K, L, dnl.p, 1e-5f, lo.p, {}, stream); });

    const int kPairs = 4096, kAll = 3 * kPairs;
    float* hr = nullptr;
    int32_t* hp = nullptr;
    ck(cudaHostAlloc(&hr, (size_t) kPairs * L * 4, cudaHostAllocMapped), "host rows");
    ck(cudaHostAlloc(&hp, (size_t) kPairs * 4, cudaHostAllocMapped), "host pairs");
    const auto from = normals((size_t) kPairs * L, 1.f, 10);
    std::memcpy(hr, from.data(), from.size() * 4);
    std::vector<int32_t> order((size_t) kAll);
    for (int i = 0; i < kAll; ++i) order[(size_t) i] = i;
    std::shuffle(order.begin(), order.end(), std::mt19937(11));
    std::memcpy(hp, order.data(), (size_t) kPairs * 4);
    auto want = normals((size_t) kAll * L, 1.f, 12);
    Dev<float> to(want);
    for (int i = 0; i < kPairs; ++i) std::memcpy(want.data() + (size_t) order[(size_t) i] * L, from.data() + (size_t) i * L, L * 4);
    moe_scatter(hr, hp, kPairs, L, to.p, stream);
    ck(cudaStreamSynchronize(stream), "sync");
    check(same(to.host(), want), "moe_scatter: the pairs' rows, the others untouched");
    if (timed) std::printf("    %d pairs: moe_scatter %.1f us\n", kPairs, median_us([&] { moe_scatter(hr, hp, kPairs, L, to.p, stream); }));

    const size_t n = (size_t) kPairs * L - 4;   // off the kernel's blocks
    Dev<float> there(std::vector<float>((size_t) kPairs * L, 7.f));
    mapped_copy(hr, there.p, n * 4, stream);
    ck(cudaStreamSynchronize(stream), "sync");
    auto copied = from;
    std::fill(copied.begin() + (std::ptrdiff_t) n, copied.end(), 7.f);
    check(same(there.host(), copied), "mapped_copy: from the host, the rest untouched");
    std::fill(hr, hr + (size_t) kPairs * L, 7.f);
    mapped_copy(there.p, hr, n * 4, stream);
    ck(cudaStreamSynchronize(stream), "sync");
    check(std::memcmp(hr, copied.data(), copied.size() * 4) == 0, "mapped_copy: back to the host");
    if (timed) std::printf("    %.1f MB: mapped_copy to the host %.1f us\n", (double) n * 4e-6, median_us([&] { mapped_copy(there.p, hr, n * 4, stream); }));
    cudaFreeHost(hr), cudaFreeHost(hp);
}

// ---- the DeltaProduct
// A window over three slots' rows, then its settling, against each conversation on its own.
void gdp_slots(const GdpShape& s, const std::vector<float>& proj, int64_t ld, const Dev<float>& dw, const Dev<float>& dal, const Dev<float>& ddt,
               const std::vector<float>& ab) {
    constexpr int S = 3, L = 2;
    const int C = s.conv_cols(), G = s.out_cols(), abn = s.heads * (1 + s.n);
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK, cf = (size_t) (s.conv - 1) * C, recs = (size_t) S * kRows;
    const std::vector<RowRun> runs{{0, 3, 2, 2}, {3, 7, 0, 7}, {0, 0, 0, 0}, {10, 1, 1, 1}};
    const int rows = 11;
    std::vector<int32_t> at((size_t) rows);
    for (const RowRun& u : runs)
        for (int i = 0; i < u.rows; ++i) at[(size_t) u.row + i] = u.slot * kRows + i;
    const auto st = normals(S * L * sf, 1.f, 51), cs = normals(S * L * cf, 1.f, 52);
    Dev<float> state(st), hist(cs), win(S * L * sf), in(L * recs * C), conv(L * recs * C), rab(L * recs * abn), out((size_t) rows * G);
    Dev<float> dp(proj), dab(ab), c1((size_t) R * C), i1((size_t) R * C), o1((size_t) R * G), s1(sf), h1(cf);
    const Dev<int32_t> dat(at);
    const Dev<RowRun> dr(runs);
    bool rows_ok = true, kept_ok = true;
    std::vector<std::vector<float>> want_s, want_h;
    for (int l = 0; l < L; ++l) {
        const GdpRecords rec{dat.p, (int64_t) (L * cf), rab.p + l * recs * abn};
        gdp_conv_prep(dp.p, ld, dw.p, hist.p + l * cf, rows, s, conv.p + l * recs * C, in.p + l * recs * C, dab.p, abn, dal.p, ddt.p, stream, &rec);
        gdp_scan(conv.p + l * recs * C, rab.p + l * recs * abn, abn, state.p + l * sf, win.p + l * sf, (int64_t) (L * sf), dr.p, (int) runs.size(), s, out.p, stream);
        const auto got = out.host();
        for (const RowRun& u : runs) {
            if (u.rows == 0) continue;
            const size_t slot = ((size_t) u.slot * L + l);
            Dev<float> ab1(std::vector<float>(ab.begin() + (size_t) u.row * abn, ab.begin() + (size_t) (u.row + u.rows) * abn));
            const Dev<RowRun> whole(std::vector<RowRun>{{0, u.rows, 0, u.rows}}), kept(std::vector<RowRun>{{0, u.keep, 0, u.keep}});
            gdp_conv_prep(dp.p + (size_t) u.row * ld, ld, dw.p, hist.p + slot * cf, u.rows, s, c1.p, i1.p, ab1.p, abn, dal.p, ddt.p, stream);
            gdp_scan(c1.p, ab1.p, abn, state.p + slot * sf, s1.p, 0, whole.p, 1, s, o1.p, stream);
            const auto w = o1.host();
            rows_ok = rows_ok && std::memcmp(w.data(), got.data() + (size_t) u.row * G, (size_t) u.rows * G * 4) == 0;
            gdp_scan(c1.p, ab1.p, abn, state.p + slot * sf, s1.p, 0, kept.p, 1, s, o1.p, stream);
            h1.set(std::vector<float>(cs.begin() + slot * cf, cs.begin() + (slot + 1) * cf));
            gdp_conv_commit(i1.p, C, 0, h1.p, 1, u.keep, s, stream);
            want_s.push_back(s1.host()), want_h.push_back(h1.host());
        }
    }
    const GdpKept k{state.p, hist.p, win.p, in.p, conv.p, rab.p, S, L};
    gdp_settle(k, dr.p, (int) runs.size(), s, stream);
    const auto sh = state.host(), hh = hist.host();
    size_t i = 0;
    for (int l = 0; l < L; ++l)
        for (const RowRun& u : runs) {
            if (u.rows == 0) continue;
            const size_t slot = ((size_t) u.slot * L + l);
            kept_ok = kept_ok && std::memcmp(want_s[i].data(), sh.data() + slot * sf, sf * 4) == 0 && std::memcmp(want_h[i].data(), hh.data() + slot * cf, cf * 4) == 0;
            ++i;
        }
    check(rows_ok, "DeltaProduct: a window of three slots, each one's own bits");
    check(kept_ok, "gdp_settle: the kept rows' states and histories, each slot's own bits");
    if (timed) std::printf("    gdp_settle %d slots, %d layers %.1f us\n", S, L, median_us([&] { gdp_settle(k, dr.p, (int) runs.size(), s, stream); }));
}

void gdp() {
    const GdpShape s;
    const int H = s.heads, N = s.n, C = s.conv_cols(), G = s.out_cols(), abn = H * (1 + N);
    const int64_t ld = C + G;
    const auto proj = normals((size_t) R * ld, 1.f, 11), w = normals((size_t) C * s.conv, 0.5f, 12), cs = normals((size_t) (s.conv - 1) * C, 1.f, 13);
    const auto ab = normals((size_t) R * abn, 1.f, 14), al = normals(H, 1.f, 15), dt = normals(H, 1.f, 16), nw = normals(G, 1.f, 17);
    const auto st = normals((size_t) H * kGdpV * kGdpK, 1.f, 18);
    Dev<float> dp(proj), dw(w), dcs(cs), dab(ab), dal(al), ddt(dt), dnw(nw), dst(st), conv((size_t) R * C), in((size_t) R * C),
        so(st.size()), out((size_t) R * G), y((size_t) R * G);
    Dev<uint8_t> yq((size_t) R * G / 32 * 36);
    const Dev<RowRun> all(std::vector<RowRun>{{0, R, 0, R}}), one(std::vector<RowRun>{{0, 1, 0, 1}});
    gdp_conv_prep(dp.p, ld, dw.p, dcs.p, R, s, conv.p, in.p, dab.p, abn, dal.p, ddt.p, stream);
    gdp_scan(conv.p, dab.p, abn, dst.p, so.p, 0, all.p, 1, s, out.p, stream);
    gdp_gate_norm(out.p, dp.p + C, ld, dnw.p, 1e-5f, R, s, y.p, yq.p, stream);
    {
        Dev<uint16_t> yb((size_t) R * G), want((size_t) R * G);
        gdp_gate_norm(out.p, dp.p + C, ld, dnw.p, 1e-5f, R, s, nullptr, nullptr, stream, yb.p);
        qwada::kernels::f32_to_bf16_bulk(y.p, want.p, (int64_t) R * G, stream);
        check(yb.host() == want.host(), "gdp_gate_norm: in BF16");
    }
    const auto ch = conv.host(), ah = dab.host(), oh = out.host(), sh = so.host(), yh = y.host(), ih = in.host();
    const auto qh = yq.host();
    Err ec, ea, eo, es, ey;
    std::vector<double> S(st.begin(), st.end()), c((size_t) C), a((size_t) abn);
    bool copied = true;
    for (int r = 0; r < R; ++r) {
        for (int i = 0; i < C; ++i) {
            double acc = 0;
            for (int j = 0; j < s.conv; ++j) {
                const int t = r - (s.conv - 1) + j;
                acc += (double) w[(size_t) i * s.conv + j] * (t >= 0 ? proj[(size_t) t * ld + i] : cs[(size_t) (s.conv - 1 + t) * C + i]);
            }
            c[(size_t) i] = acc * sigmoid(acc);
            copied = copied && ih[(size_t) r * C + i] == proj[(size_t) r * ld + i];
        }
        for (int v = 0; v < H * (1 + N); ++v) {
            double ss = 1e-6;
            for (int i = 0; i < kGdpK; ++i) ss += c[(size_t) v * kGdpK + i] * c[(size_t) v * kGdpK + i];
            for (int i = 0; i < kGdpK; ++i) c[(size_t) v * kGdpK + i] /= std::sqrt(ss);
        }
        for (int i = 0; i < abn; ++i) {
            const double x = ab[(size_t) r * abn + i];
            a[(size_t) i] = i < H ? std::exp(-std::exp((double) al[(size_t) i]) * std::log1p(std::exp(x + dt[(size_t) i]))) : sigmoid(x);
            ea.add(ah[(size_t) r * abn + i], a[(size_t) i]);
        }
        for (int i = 0; i < C; ++i) ec.add(ch[(size_t) r * C + i], c[(size_t) i]);
        for (int h = 0; h < H; ++h) {
            double* Sh = S.data() + (size_t) h * kGdpV * kGdpK;
            for (int i = 0; i < kGdpV * kGdpK; ++i) Sh[i] *= a[(size_t) h];
            for (int j = 0; j < N; ++j) {
                const double* k = c.data() + s.q_cols() + ((size_t) h * N + j) * kGdpK;
                const double* v = c.data() + s.q_cols() + s.k_cols() + ((size_t) h * N + j) * kGdpV;
                for (int m = 0; m < kGdpV; ++m) {
                    const double d = a[(size_t) H + h * N + j] * (v[m] - std::inner_product(k, k + kGdpK, Sh + (size_t) m * kGdpK, 0.0));
                    for (int i = 0; i < kGdpK; ++i) Sh[(size_t) m * kGdpK + i] += d * k[i];
                }
            }
            std::vector<double> t(kGdpV);
            double ss = 0;
            for (int m = 0; m < kGdpV; ++m) {
                const double o = std::inner_product(c.data() + (size_t) h * kGdpK, c.data() + (size_t) (h + 1) * kGdpK, Sh + (size_t) m * kGdpK, 0.0) / std::sqrt((double) kGdpK);
                eo.add(oh[((size_t) r * H + h) * kGdpV + m], o);
                const double g = proj[(size_t) r * ld + C + h * kGdpV + m];
                t[(size_t) m] = o * g * sigmoid(g);
                ss += t[(size_t) m] * t[(size_t) m];
            }
            for (int m = 0; m < kGdpV; ++m)
                ey.add(yh[((size_t) r * H + h) * kGdpV + m], t[(size_t) m] / std::sqrt(ss / kGdpV + 1e-5) * nw[(size_t) h * kGdpV + m]);
        }
    }
    for (size_t i = 0; i < S.size(); ++i) es.add(sh[i], S[i]);
    check(copied && ec.rel() < 1e-6 && ea.rel() < 1e-6, "gdp_conv_prep: " + sci(ec.rel()) + ", decays and betas " + sci(ea.rel()));
    check(eo.rel() < 1e-5 && es.rel() < 1e-5, "gdp_scan: outputs " + sci(eo.rel()) + ", state " + sci(es.rel()));
    check(ey.rel() < 1e-5 && same_codes(qh, q8_1(y, G, R)), "gdp_gate_norm: " + sci(ey.rel()) + " and its codes");

    // a row at a time, the state and the convolution's history moved on after each; then replayed from the records
    dab.set(ab);
    Dev<float> state(st), hist(cs), o1((size_t) R * G);
    for (int r = 0; r < R; ++r) {
        gdp_conv_prep(dp.p + (size_t) r * ld, ld, dw.p, hist.p, 1, s, conv.p + (size_t) r * C, in.p + (size_t) r * C, dab.p + (size_t) r * abn, abn, dal.p, ddt.p, stream);
        gdp_scan(conv.p + (size_t) r * C, dab.p + (size_t) r * abn, abn, state.p, state.p, 0, one.p, 1, s, o1.p + (size_t) r * G, stream);
        gdp_conv_commit(in.p + (size_t) r * C, C, 0, hist.p, 1, 1, s, stream);
    }
    Dev<float> whole(cs);
    gdp_conv_commit(in.p, C, 0, whole.p, 1, R, s, stream);
    check(same(o1.host(), oh) && same(state.host(), sh) && same(hist.host(), whole.host()), "DeltaProduct: a row at a time, the window's bits");

    gdp_slots(s, proj, ld, dw, dal, ddt, ab);

    // the prompt's scan of the same rows, over the window's prepared inputs
    const int64_t lab = gdp_prompt_ab_cols(s);
    std::vector<float> wide((size_t) R * lab);
    for (int r = 0; r < R; ++r) std::copy(ah.begin() + (size_t) r * abn, ah.begin() + (size_t) (r + 1) * abn, wide.begin() + (size_t) r * lab);
    Dev<float> dwide(wide), pconv(ch), pst(st), pout((size_t) R * G);
    gdp_scan_prompt(pconv.p, dwide.p, lab, pst.p, pst.p, R, s, pout.p, stream);
    const auto poh = pout.host(), psh = pst.host();
    Err po, ps;
    for (size_t i = 0; i < oh.size(); ++i) po.add(poh[i], oh[i]);
    for (size_t i = 0; i < S.size(); ++i) ps.add(psh[i], S[i]);
    check(po.rel() < 1e-5 && ps.rel() < 1e-5, "gdp_scan_prompt: outputs " + sci(po.rel()) + ", state " + sci(ps.rel()));
    dwide.set(wide), pst.set(st);
    gdp_scan_prompt(pconv.p, dwide.p, lab, pst.p, pst.p, 5, s, pout.p, stream);
    gdp_scan_prompt(pconv.p + (size_t) 5 * C, dwide.p + 5 * lab, lab, pst.p, pst.p, R - 5, s, pout.p + (size_t) 5 * G, stream);
    check(same(pout.host(), poh) && same(pst.host(), psh), "gdp_scan_prompt: two chunks, the bits of one");
    if (timed) {
        constexpr int T = 4096;
        Dev<float> c4((size_t) T * C), a4((size_t) T * lab), o4((size_t) T * G);
        std::printf("    gdp_scan_prompt T=%d %.1f us\n", T, median_us([&] { gdp_scan_prompt(c4.p, a4.p, lab, pst.p, pst.p, T, s, o4.p, stream); }));
    }
    bench("gdp_conv_prep", [&](int n) { gdp_conv_prep(dp.p, ld, dw.p, dcs.p, n, s, conv.p, in.p, dab.p, abn, dal.p, ddt.p, stream); });
    std::vector<RowRun> by_rows((size_t) R + 1);
    for (int n = 1; n <= R; ++n) by_rows[(size_t) n] = {0, n, 0, n};
    const Dev<RowRun> widths(by_rows);
    bench("gdp_scan", [&](int n) { gdp_scan(conv.p, dab.p, abn, dst.p, so.p, 0, widths.p + n, 1, s, out.p, stream); });
    bench("gdp_gate_norm", [&](int n) { gdp_gate_norm(out.p, dp.p + C, ld, dnw.p, 1e-5f, n, s, y.p, yq.p, stream); });
}

// ---- the sparse attention
double e4m3(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return c & 0x80 ? -v : v;
}
double scale_of(const uint8_t* p) {
    float f;
    std::memcpy(&f, p, 4);
    return f;
}
void sdsa(KvFmt fmt, int64_t keys, const char* name) {
    constexpr int H = 16, IH = 4, K = 2048;
    const auto src = normals((size_t) R * 2 * kSdsaHeadDim, 1.f, 21);
    SdsaCache c;
    c.fmt = fmt;
    c.kv_cs = c.idx_cs = fmt == KvFmt::Bf16 ? 1024 + 132 : 528 + 132;
    Dev<uint8_t> cells((size_t) keys * c.kv_cs);
    c.kv = cells.p, c.idx = cells.p + kv_row_bytes(fmt);
    // fill the cache a window at a time, the indexer's keys with it
    const auto kn = normals(kIdxDim, 0.3f, 22), kb = normals(kIdxDim, 0.3f, 23);
    Dev<float> dkn(kn), dkb(kb), qf((size_t) R * IH * kIdxDim), qw((size_t) R * IH);
    constexpr int64_t ld_kw = kIdxDim + IH;
    std::vector<float> want;
    std::vector<float> kw, iq = normals((size_t) R * IH * kIdxDim, 1.f, 24);
    Dev<float> diq(iq), dkw((size_t) R * ld_kw), dkv((size_t) R * 2 * kSdsaHeadDim);
    Dev<int32_t> dpos((size_t) R);
    std::vector<int32_t> pos(R);
    std::vector<float> all_k, last_kw;
    for (int64_t p0 = 0; p0 < keys; p0 += R) {
        const int n = (int) std::min<int64_t>(R, keys - p0);
        for (int r = 0; r < R; ++r) pos[(size_t) r] = (int32_t) std::min(p0 + r, keys - 1);
        dpos.set(pos);
        last_kw = normals((size_t) R * ld_kw, 1.f, (uint32_t) (100 + p0));
        const auto kv = normals((size_t) R * 2 * kSdsaHeadDim, 1.f, (uint32_t) (200000 + p0));
        dkw.set(last_kw), dkv.set(kv);
        kv_store(dkv.p, dkv.p + kSdsaHeadDim, 2 * kSdsaHeadDim, dpos.p, n, c, stream);
        idx_prepare(diq.p, dkw.p, ld_kw, dkn.p, dkb.p, 1e-6f, dpos.p, n, IH, 0.044f, c, qf.p, qw.p, stream);
        all_k.insert(all_k.end(), kv.begin(), kv.begin() + (size_t) n * 2 * kSdsaHeadDim);
    }
    const auto h = cells.host();
    const size_t kvb = kv_row_bytes(fmt);
    const auto key_value = [&](int64_t p, int part, int i) {   // part 0 key, 1 value
        const uint8_t* row = h.data() + (size_t) p * c.kv_cs;
        if (fmt == KvFmt::Bf16) {
            uint16_t b;
            std::memcpy(&b, row + 2 * (part * 256 + i), 2);
            const uint32_t u = (uint32_t) b << 16;
            float f;
            std::memcpy(&f, &u, 4);
            return (double) f;
        }
        const uint8_t code = row[part * 256 + i];
        return (fmt == KvFmt::Fp8 ? e4m3(code) : (double) (int8_t) code) * scale_of(row + 512 + 4 * (part * 2 + i / 128));
    };
    Err ek;
    for (int64_t p = 0; p < keys; p += 7)
        for (int part = 0; part < 2; ++part)
            for (int i = 0; i < 256; ++i) ek.add(key_value(p, part, i), all_k[((size_t) p * 2 + part) * 256 + i]);
    check(ek.rel() < (fmt == KvFmt::Fp8 ? 0.03 : 0.01), std::string("kv_store ") + name + ": the values back within " + sci(ek.rel()));

    // the last window's rows, at positions spread over the cache: some below top_k keys, some past it
    for (int r = 0; r < R; ++r) pos[(size_t) r] = (int32_t) (r < 4 ? std::min<int64_t>(keys - 1, (r + 1) * 300) : keys - 1 - (R - 1 - r) * 5);
    dpos.set(pos);
    const auto qfh = qf.host(), qwh = qw.host();
    const auto q = normals((size_t) R * H * kSdsaHeadDim, 1.f, 25);
    Dev<float> dq(q), out((size_t) R * H * kSdsaHeadDim), scores((size_t) R * keys);
    Dev<uint8_t> oq((size_t) R * H * kSdsaHeadDim / 32 * 36), ascr(attn_scratch_bytes(R, H, K, keys)), tscr(idx_topk_scratch_bytes(R, K, keys));
    Dev<int32_t> sel((size_t) R * K);
    const auto run = [&](int r0, int n) {
        idx_scores(qf.p + (size_t) r0 * IH * kIdxDim, qw.p + (size_t) r0 * IH, dpos.p + r0, n, IH, K, c, keys, scores.p + (size_t) r0 * keys, keys, stream);
        idx_topk(scores.p + (size_t) r0 * keys, keys, dpos.p + r0, n, K, keys, sel.p + (size_t) r0 * K, tscr.p, stream);
        sdsa_attend(dq.p + (size_t) r0 * H * kSdsaHeadDim, H * kSdsaHeadDim, dpos.p + r0, sel.p + (size_t) r0 * K, n, H, K, 1.f / 16, c, keys, ascr.p,
                    out.p + (size_t) r0 * H * kSdsaHeadDim, stream);
        sdsa_attend_q8_1(dq.p + (size_t) r0 * H * kSdsaHeadDim, H * kSdsaHeadDim, dpos.p + r0, sel.p + (size_t) r0 * K, n, H, K, 1.f / 16, c, keys, ascr.p,
                         oq.p + (size_t) r0 * H * kSdsaHeadDim / 32 * 36, stream);
    };
    run(0, R);
    const auto sc = scores.host(), oh = out.host();
    const auto se = sel.host();
    const auto qh = oq.host();
    Err es, eo;
    bool top = true;
    for (int r : {0, 3, 4, R - 1}) {
        const int64_t n = (int64_t) pos[(size_t) r] + 1;
        std::vector<int64_t> use((size_t) std::min<int64_t>(n, K));
        std::iota(use.begin(), use.end(), 0);
        if (n > K) {
            std::vector<int64_t> o((size_t) n);
            std::iota(o.begin(), o.end(), 0);
            const float* row = sc.data() + (size_t) r * keys;
            for (int64_t p = 0; p < n; p += 3) {
                const uint8_t* ir = h.data() + (size_t) p * c.kv_cs + kvb;
                double v = 0;
                for (int j = 0; j < IH; ++j) {
                    double d = 0;
                    for (int i = 0; i < kIdxDim; ++i) d += (double) qfh[((size_t) r * IH + j) * kIdxDim + i] * e4m3(ir[i]);
                    v += qwh[(size_t) r * IH + j] * std::max(d, 0.0);
                }
                es.add(row[p], v * scale_of(ir + kIdxDim));
            }
            std::stable_sort(o.begin(), o.end(), [&](int64_t a, int64_t b) { return row[a] > row[b]; });
            std::copy(o.begin(), o.begin() + K, use.begin());
            std::sort(use.begin(), use.end());
            for (int i = 0; i < K; ++i) top = top && se[(size_t) r * K + i] == use[(size_t) i];
        }
        for (int j = 0; j < H; j += 5) {
            std::vector<double> s(use.size()), v(kSdsaHeadDim);
            double mx = -1e300, sum = 0;
            for (size_t i = 0; i < use.size(); ++i) {
                double d = 0;
                for (int e = 0; e < kSdsaHeadDim; ++e) d += q[((size_t) r * H + j) * kSdsaHeadDim + e] * key_value(use[i], 0, e);
                s[i] = d / 16, mx = std::max(mx, s[i]);
            }
            for (size_t i = 0; i < use.size(); ++i) {
                const double p = std::exp(s[i] - mx);
                sum += p;
                for (int e = 0; e < kSdsaHeadDim; ++e) v[(size_t) e] += p * key_value(use[i], 1, e);
            }
            for (int e = 0; e < kSdsaHeadDim; ++e) eo.add(oh[((size_t) r * H + j) * kSdsaHeadDim + e], v[(size_t) e] / sum);
        }
    }
    check(es.rel() < 1e-6 && top, std::string("indexer ") + std::to_string(keys) + " keys: scores " + sci(es.rel()) + ", top-k exact");
    check(eo.rel() < 2e-2, std::string("attention ") + name + ": " + sci(eo.rel()) + " (BF16 operands)");
    check(same_codes(qh, q8_1(out, H * kSdsaHeadDim, R)), "attention: the q8_1 form's codes");
    Dev<float> orow(oh.size());
    sdsa_attend_rows(dq.p, H * kSdsaHeadDim, dpos.p, sel.p, R, H, K, 1.f / 16, c, orow.p, stream);
    Err er;
    const auto roh = orow.host();
    for (size_t i = 0; i < oh.size(); ++i) er.add(roh[i], oh[i]);
    sdsa_attend_rows(dq.p + (size_t) 7 * H * kSdsaHeadDim, H * kSdsaHeadDim, dpos.p + 7, sel.p + (size_t) 7 * K, 1, H, K, 1.f / 16, c, orow.p, stream);
    const auto r7 = orow.host();
    check(er.rel() < 5e-3 && std::memcmp(r7.data(), roh.data() + (size_t) 7 * H * kSdsaHeadDim, (size_t) H * kSdsaHeadDim * 4) == 0,
          "sdsa_attend_rows: within " + sci(er.rel()) + " of the window's, a row alone its bits");
    for (int r = 0; r < R; ++r) run(r, 1);
    bool scored = true;
    const auto s1 = scores.host();
    for (int r = 0; r < R; ++r)
        if (pos[(size_t) r] + 1 > K) scored = scored && std::memcmp(s1.data() + (size_t) r * keys, sc.data() + (size_t) r * keys, ((size_t) pos[(size_t) r] + 1) * 4) == 0;
    check(scored && same(sel.host(), se) && same(out.host(), oh) && same(oq.host(), qh), "sparse attention: rows alone, the window's bits");

    // a second conversation's cells before the first's in one range: each row its own conversation's bits
    {
        std::vector<uint8_t> both(2 * h.size());
        for (int64_t p = 0; p < keys; ++p) std::memcpy(both.data() + (size_t) p * c.kv_cs, h.data() + (size_t) (keys - 1 - p) * c.kv_cs, (size_t) c.kv_cs);
        std::copy(h.begin(), h.end(), both.begin() + (std::ptrdiff_t) h.size());
        Dev<uint8_t> two(both);
        SdsaCache c2 = c, other = c;
        c2.kv = two.p, c2.idx = two.p + kv_row_bytes(fmt);
        other = c2;
        const std::vector<RowTile> tiles{{0, 4}, {4, 3}, {0, 0}, {7, 4}, {11, 4}, {15, 1}};
        const std::vector<int> conv{1, 0, 0, 1, 0, 0};
        std::vector<int32_t> first((size_t) R);
        for (size_t t = 0; t < tiles.size(); ++t)
            for (int i = 0; i < tiles[t].rows; ++i) first[(size_t) tiles[t].row + i] = conv[t] * (int32_t) keys;
        const Dev<int32_t> df(first);
        const Dev<RowTile> dt(tiles);
        const RowCells at{df.p, dt.p, (int) tiles.size()};
        idx_scores(qf.p, qw.p, dpos.p, R, IH, K, c2, keys, scores.p, keys, stream, at);
        idx_topk(scores.p, keys, dpos.p, R, K, keys, sel.p, tscr.p, stream);
        sdsa_attend_q8_1(dq.p, H * kSdsaHeadDim, dpos.p, sel.p, R, H, K, 1.f / 16, c2, keys, ascr.p, oq.p, stream, at);
        const auto sj = scores.host();
        const auto oj = oq.host();
        const size_t row_q = (size_t) H * kSdsaHeadDim / 32 * 36;
        bool ok = true;
        for (int r = 0; r < R; ++r) {
            const SdsaCache& own = first[(size_t) r] ? c : other;
            idx_scores(qf.p + (size_t) r * IH * kIdxDim, qw.p + (size_t) r * IH, dpos.p + r, 1, IH, K, own, keys, scores.p, keys, stream);
            idx_topk(scores.p, keys, dpos.p + r, 1, K, keys, sel.p, tscr.p, stream);
            sdsa_attend_q8_1(dq.p + (size_t) r * H * kSdsaHeadDim, H * kSdsaHeadDim, dpos.p + r, sel.p, 1, H, K, 1.f / 16, own, keys, ascr.p, oq.p, stream);
            if (pos[(size_t) r] + 1 > K) ok = ok && std::memcmp(scores.host().data(), sj.data() + (size_t) r * keys, ((size_t) pos[(size_t) r] + 1) * 4) == 0;
            ok = ok && std::memcmp(oq.host().data(), oj.data() + (size_t) r * row_q, row_q) == 0;
        }
        check(ok, std::string("sparse attention ") + name + ": rows of two conversations, each one's own bits");
        kv_store(dkv.p, dkv.p + kSdsaHeadDim, 2 * kSdsaHeadDim, dpos.p, R, c2, stream, at);
        idx_prepare(diq.p, dkw.p, ld_kw, dkn.p, dkb.p, 1e-6f, dpos.p, R, IH, 0.044f, c2, qf.p, qw.p, stream, at);
        const auto joint = two.host();
        two.set(both);
        for (int r = 0; r < R; ++r) {
            SdsaCache own = c2;
            own.kv += (size_t) first[(size_t) r] * c.kv_cs, own.idx += (size_t) first[(size_t) r] * c.kv_cs;
            kv_store(dkv.p + (size_t) r * 2 * kSdsaHeadDim, dkv.p + (size_t) r * 2 * kSdsaHeadDim + kSdsaHeadDim, 2 * kSdsaHeadDim, dpos.p + r, 1, own, stream);
            idx_prepare(diq.p + (size_t) r * IH * kIdxDim, dkw.p + (size_t) r * ld_kw, ld_kw, dkn.p, dkb.p, 1e-6f, dpos.p + r, 1, IH, 0.044f, own, qf.p, qw.p, stream);
        }
        ck(cudaStreamSynchronize(stream), "sync");
        check(same(joint, two.host()), std::string("cache rows ") + name + ": two conversations, the same cells");
        idx_prepare(diq.p, dkw.p, ld_kw, dkn.p, dkb.p, 1e-6f, dpos.p, R, IH, 0.044f, c, qf.p, qw.p, stream);
    }
    if (fmt != KvFmt::Fp8) return;
    for (int32_t& p : pos) p = (int32_t) keys - 1;
    dpos.set(pos);
    bench("idx_scores", [&](int n) { idx_scores(qf.p, qw.p, dpos.p, n, IH, K, c, keys, scores.p, keys, stream); });
    bench("idx_topk", [&](int n) { idx_topk(scores.p, keys, dpos.p, n, K, keys, sel.p, tscr.p, stream); });
    if (timed) {
        constexpr int T = 2048;
        Dev<float> qf2(tile(qf.host(), T / R)), qw2(tile(qw.host(), T / R)), q2(tile(q, T / R)), s2((size_t) T * keys), o2((size_t) T * H * kSdsaHeadDim);
        Dev<int32_t> p2(tile(pos, T / R)), sel2((size_t) T * K);
        Dev<uint8_t> t2(idx_topk_scratch_bytes(T, K, keys));
        std::printf("    %d rows of %lld keys: idx_scores %.0f us", T, (long long) keys, median_us([&] { idx_scores(qf2.p, qw2.p, p2.p, T, IH, K, c, keys, s2.p, keys, stream); }));
        std::printf(", idx_topk %.0f us", median_us([&] { idx_topk(s2.p, keys, p2.p, T, K, keys, sel2.p, t2.p, stream); }));
        std::printf(", sdsa_attend_rows %.0f us\n", median_us([&] { sdsa_attend_rows(q2.p, H * kSdsaHeadDim, p2.p, sel2.p, T, H, K, 1.f / 16, c, o2.p, stream); }));
    }
    bench("sdsa_attend_q8_1", [&](int n) {
        sdsa_attend_q8_1(dq.p, H * kSdsaHeadDim, dpos.p, sel.p, n, H, K, 1.f / 16, c, keys, ascr.p, oq.p, stream);
    });
}

// idx_select's keys against those of idx_scores and idx_topk: rows of few and of many keys, keys that repeat (ties), rows whose
// scores are all equal, negative head weights, and rows few enough to have their keys split.
void selected_keys() {
    constexpr int IH = 4, K = 2048, kRare = 8;   // the keys' first dimensions are positive ever more rarely
    constexpr int64_t keys = 150000, cs = 3 * 144;   // the keys of three layers side by side
    std::mt19937 rng(31);
    std::vector<uint8_t> cells((size_t) (keys * cs));
    for (int64_t p = 0; p < keys; ++p) {
        uint8_t* row = cells.data() + p * cs;
        if (p >= 9000 && p % 3 == 0) {
            std::memcpy(row, row - 9000 * cs, kIdxRowBytes);
            continue;
        }
        for (int i = 0; i < kIdxDim; ++i) row[i] = (uint8_t) ((rng() & 0x80) | (0x30 + rng() % 0x30));
        for (int i = 0, rare = 2; i < kRare; ++i, rare *= 3) row[i] = (uint8_t) ((row[i] & 0x7f) | (rng() % (unsigned) rare ? 0x80 : 0));
        const float s = std::ldexp(1.f, -(int) (rng() % 2) - 4);
        std::memcpy(row + kIdxDim, &s, 4);
    }
    const Dev<uint8_t> dc(cells);
    SdsaCache c;
    c.idx = dc.p, c.idx_cs = cs;
    const auto compare = [&](int rows, int64_t last, const char* what) {
        std::vector<float> qf((size_t) rows * IH * kIdxDim), qw((size_t) rows * IH);
        for (float& v : qf) v = (float) e4m3((uint8_t) ((rng() & 0x80) | (0x30 + rng() % 0x30)));
        for (float& v : qw) v = (float) ((int) (rng() % 1000) - 200) * 1e-3f;
        std::vector<int32_t> pos((size_t) rows);
        for (int r = 0; r < rows; ++r) pos[(size_t) r] = (int32_t) (last - 1 - (rows - 1 - r) % last);
        for (int r = 5; r < rows; r += 37) std::fill_n(qf.begin() + (ptrdiff_t) r * IH * kIdxDim, IH * kIdxDim, 0.f);
        for (int r = 6; r < rows; r += 7) {   // most scores are zero
            std::fill_n(qf.begin() + (ptrdiff_t) r * IH * kIdxDim, IH * kIdxDim, 0.f);
            for (int h = 0; h < IH; ++h) qf[((size_t) r * IH + h) * kIdxDim + (size_t) (r / 7 % kRare)] = 1.f;
        }
        const Dev<float> dq(qf), dw(qw);
        const Dev<int32_t> dp(pos);
        Dev<float> scores((size_t) rows * last);
        Dev<int32_t> a((size_t) rows * K), b((size_t) rows * K);
        Dev<uint8_t> top(idx_topk_scratch_bytes(rows, K, last)), scr(idx_select_bytes(rows, K, last));
        ck(cudaMemset(a.p, 0, (size_t) rows * K * 4), "set"), ck(cudaMemset(b.p, 0, (size_t) rows * K * 4), "set");
        idx_scores(dq.p, dw.p, dp.p, rows, IH, K, c, last, scores.p, last, stream);
        idx_topk(scores.p, last, dp.p, rows, K, last, a.p, top.p, stream);
        idx_select(dq.p, dw.p, dp.p, rows, IH, K, c, last, b.p, scr.p, scr.n, stream);
        ck(cudaStreamSynchronize(stream), "sync");
        check(same(a.host(), b.host()), std::string("idx_select: ") + what + ", the keys of idx_scores and idx_topk");
        if (timed)
            std::printf("    %d rows of %lld keys: idx_scores and idx_topk %.0f us, idx_select %.0f us\n", rows, (long long) last, median_us([&] {
                            idx_scores(dq.p, dw.p, dp.p, rows, IH, K, c, last, scores.p, last, stream);
                            idx_topk(scores.p, last, dp.p, rows, K, last, a.p, top.p, stream);
                        }), median_us([&] { idx_select(dq.p, dw.p, dp.p, rows, IH, K, c, last, b.p, scr.p, scr.n, stream); }));
    };
    compare(70, 2100, "few rows");
    compare(100, keys, "few rows of many keys");
    compare(4100, 2100, "rows on both sides of top_k keys");
    compare(9000, 9001, "rows in two steps");
    compare(4096, 50000, "one step");
}

// The encoder's attention of sharp and flat rows against one in double.
void vision_attention() {
    constexpr int H = 4, D = kVisionHead, W = H * D;
    for (const int n : {64, 333, 1200}) {
        const int R = n * W;
        Dev<uint16_t> q((size_t) R), k((size_t) R), v((size_t) R), out((size_t) R);
        for (const auto& [to, sd, seed] : {std::tuple{&q, 2.f, 911u}, {&k, 2.f, 912u}, {&v, 1.f, 913u}}) {
            const std::vector<float> x = normals((size_t) R, sd, seed);
            std::vector<uint16_t> h((size_t) R);
            for (size_t i = 0; i < h.size(); ++i) {
                const float a = std::fabs(x[i]);
                int e = 0;
                const float m = std::frexp(a, &e);
                h[i] = (uint16_t) ((x[i] < 0 ? 0x8000 : 0) | (e < -12 ? 0 : (e + 14) << 10 | std::min(1023, (int) (m * 2048.f) - 1024)));
            }
            to->set(h);
        }
        v_attention(q.p, k.p, v.p, n, H, out.p, stream);
        ck(cudaStreamSynchronize(stream), "v_attention");
        const auto hq = q.host(), hk = k.host(), hv = v.host(), ho = out.host();
        Err e;
        for (const int r : {0, 1, n / 2, n - 9, n - 1})
            for (int h = 0; h < H; ++h) {
                const auto at = [&](const std::vector<uint16_t>& x, int row, int d) { return (double) fp16(x[((size_t) row * H + h) * D + d]); };
                std::vector<double> p((size_t) n), y(D, 0.0);
                for (int j = 0; j < n; ++j)
                    for (int d = 0; d < D; ++d) p[(size_t) j] += at(hq, r, d) * at(hk, j, d) / std::sqrt((double) D);
                const double top = *std::max_element(p.begin(), p.end());
                double sum = 0;
                for (double& x : p) sum += x = std::exp(x - top);
                for (int j = 0; j < n; ++j)
                    for (int d = 0; d < D; ++d) y[(size_t) d] += p[(size_t) j] / sum * at(hv, j, d);
                for (int d = 0; d < D; ++d) e.add(bf16(ho[((size_t) r * H + h) * D + d]), y[(size_t) d]);
            }
        check(e.rel() < 3e-3, "v_attention, " + std::to_string(n) + " rows: " + sci(e.rel()));
    }
}

// The products with the step behind them against the library's product and the step's own kernels: the same bits.
void fused_products() {
    constexpr int K = 3072, kMost = 13443;
    const GdpShape s;
    const int cc = s.conv_cols(), P = cc + s.out_cols(), lab = s.heads * (1 + s.n), last = (s.conv - 1) * cc;
    std::mt19937 rng(53);
    std::normal_distribution<float> nd;
    const auto normal = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (float& x : v) x = scale * nd(rng);
        return v;
    };
    Dev<uint16_t> x((size_t) kMost * K), w((size_t) P * K);
    for (const auto& [to, scale] : {std::pair{&x, 1.f}, {&w, 0.02f}}) {
        const Dev<float> from(normal(to->n, scale));
        qwada::kernels::f32_to_bf16_bulk(from.p, to->p, (int64_t) to->n, stream);
        ck(cudaStreamSynchronize(stream), "sync");
    }
    const Dev<float> taps(normal((size_t) cc * s.conv, 0.5f)), zero(std::vector<float>((size_t) lab, 0.f));
    const std::vector<float> before = normal((size_t) last, 1.f);
    Dev<float> raw((size_t) kMost * P), ab((size_t) kMost * lab);
    cublasHandle_t blas = nullptr;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS");
    const auto product = [&](int cols, int rows) {
        const float one = 1.f, none = 0.f;
        if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, cols, rows, K, &one, w.p, CUDA_R_16BF, K, x.p, CUDA_R_16BF, K, &none, raw.p, CUDA_R_32F,
                         cols, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cublasGemmEx");
    };
    for (const auto& [cols, rows] : {std::pair{4096, 3000}, {4096, kMost}, {12288, 1500}, {12288, kMost}}) {
        Dev<uint16_t> a((size_t) rows * cols), b((size_t) rows * cols);
        const auto apart = [&] { product(cols, rows), relu2_bf16(raw.p, a.p, (int64_t) rows * cols, 10.f, stream); };
        const auto fused = [&] { return relu2_product(w.p, cols, K, x.p, rows, 10.f, b.p, stream); };
        if (!fused()) {
            std::printf("  relu2_product: not in this build\n");
            break;
        }
        apart();
        ck(cudaStreamSynchronize(stream), "sync");
        check(same(a.host(), b.host()), "relu2_product: the library's product and relu2_bf16, " + std::to_string(rows) + " rows");
        if (timed) std::printf("    %d rows of %d: apart %.0f us, relu2_product %.0f us\n", rows, cols, median_us(apart), median_us([&] { fused(); }));
    }
    for (const int rows : {6913, 7040, 9002, kMost}) {
        const size_t n = (size_t) rows * cc;
        Dev<float> ca(n), cb(n), sa(before), sb(before), ga((size_t) rows * s.out_cols()), tails(gdp_tail_floats(rows, s));
        const auto apart = [&] {
            product(P, rows);
            gdp_conv_prep(raw.p, P, taps.p, sa.p, rows, s, ca.p, nullptr, ab.p, lab, zero.p, zero.p, stream);
            gdp_conv_commit(raw.p, P, 0, sa.p, 1, rows, s, stream);
        };
        const auto fused = [&] { return gdp_in_product(w.p, K, x.p, rows, s, taps.p, sb.p, tails.p, cb.p, ga.p, stream); };
        if (!fused()) {
            std::printf("  gdp_in_product: not in this build\n");
            break;
        }
        apart();
        std::vector<float> gate((size_t) rows * s.out_cols());
        const size_t line = (size_t) s.out_cols() * 4;
        ck(cudaStreamSynchronize(stream), "sync");
        ck(cudaMemcpy2D(gate.data(), line, raw.p + cc, (size_t) P * 4, line, (size_t) rows, cudaMemcpyDeviceToHost), "gate");
        check(same(ca.host(), cb.host()) && same(sa.host(), sb.host()) && same(gate, ga.host()),
              "gdp_in_product: the library's product, gdp_conv_prep and _commit, " + std::to_string(rows) + " rows");
        const size_t keep = (size_t) (s.conv - 1) * cc;
        const auto inner = tails.host();
        bool whole = true;
        for (const int tile : {1, 20, (rows - 1) / kGdpTailRows}) {
            gdp_conv_commit(raw.p, P, 0, sa.p, 1, tile * kGdpTailRows, s, stream);
            const auto want = sa.host();
            whole = whole && std::equal(want.begin(), want.begin() + (std::ptrdiff_t) keep, inner.begin() + (std::ptrdiff_t) ((size_t) (tile - 1) * keep));
        }
        check(whole, "gdp_in_product: the histories inside the rows, gdp_conv_commit's");
        if (timed) std::printf("    %d rows: apart %.0f us, gdp_in_product %.0f us\n", rows, median_us(apart), median_us([&] { fused(); }));
    }
    cublasDestroy(blas);
}

// The encoder's products with the step behind them against the library's product and the step.
void vision_products() {
    constexpr int H = 16, W = H * kVisionHead, F = 6144, kMost = 12100;
    Dev<uint16_t> x((size_t) kMost * W), w((size_t) 2 * F * W);
    for (const auto& [to, scale, seed] : {std::tuple{&x, 1.f, 921u}, {&w, 0.03f, 922u}}) {
        const Dev<float> from(normals(to->n, scale, seed));
        qwada::kernels::f32_to_bf16_bulk(from.p, to->p, (int64_t) to->n, stream);
        ck(cudaStreamSynchronize(stream), "sync");
    }
    Dev<float> raw((size_t) kMost * 2 * F);
    cublasHandle_t blas = nullptr;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS");
    const auto product = [&](int cols, int rows) {
        const float one = 1.f, none = 0.f;
        if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, cols, rows, W, &one, w.p, CUDA_R_16BF, W, x.p, CUDA_R_16BF, W, &none, raw.p, CUDA_R_32F,
                         cols, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cublasGemmEx");
    };
    for (const auto& [rows, gx] : {std::pair{1024, 32}, {4144, 74}, {6820, 110}, {kMost, 110}}) {
        const size_t n = (size_t) rows * W;
        Dev<uint16_t> q(n), k(n), v(n), q2(n), k2(n), v2(n), g((size_t) rows * F), g2((size_t) rows * F);
        const auto qkv = [&, rows = rows, gx = gx] { product(3 * W, rows), v_qkv_rope(raw.p, rows, gx, H, kVisionHead, 1e4f, q.p, k.p, v.p, stream); };
        const auto qkv_fused = [&, rows = rows, gx = gx] { return v_qkv_product(w.p, x.p, rows, gx, H, 1e4f, q2.p, k2.p, v2.p, stream); };
        const auto gated = [&, rows = rows] { product(2 * F, rows), v_swiglu(raw.p, rows, F, g.p, stream); };
        const auto gated_fused = [&, rows = rows] { return v_swiglu_product(w.p, F, W, x.p, rows, g2.p, stream); };
        if (!qkv_fused() || !gated_fused()) {
            std::printf("  v_qkv_product: not in this build\n");
            break;
        }
        qkv(), gated();
        ck(cudaStreamSynchronize(stream), "sync");
        // the library may add up in another order: then the values differ in their last bits
        const auto near = [&](const Dev<uint16_t>& a, const Dev<uint16_t>& b, float (*value)(uint16_t), double most, const std::string& what) {
            const auto ha = a.host(), hb = b.host();
            Err e;
            for (size_t i = 0; i < ha.size(); ++i) e.add(value(hb[i]), value(ha[i]));
            check(e.rel() <= most, what + ", " + std::to_string(rows) + " rows: " + (same(ha, hb) ? "the library's bits" : sci(e.rel())));
        };
        near(q, q2, fp16, 1e-4, "v_qkv_product q"), near(k, k2, fp16, 1e-4, "v_qkv_product k"), near(v, v2, fp16, 1e-4, "v_qkv_product v");
        near(g, g2, bf16, 1e-3, "v_swiglu_product");
        if (timed)
            std::printf("    %d rows: apart %.0f and %.0f us, v_qkv_product %.0f us, v_swiglu_product %.0f us\n", rows, median_us(qkv), median_us(gated),
                        median_us([&] { qkv_fused(); }), median_us([&] { gated_fused(); }));
    }
    cublasDestroy(blas);
}

// The drafter's pick against the row's argmax and softmax in double.
void draft_picks() {
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 3.f);
    bool id_ok = true;
    double worst = 0;
    for (const int V : {262144, 4096 * 3 + 5, 100}) {
        Dev<uint8_t> scr(draft_pick_scratch_bytes(V, 3));
        Dev<int32_t> id(3);
        Dev<float> prob(3);
        for (int round = 0; round < 6; ++round) {
            std::vector<float> x((size_t) V);
            for (float& v : x) v = nd(rng) - 40.f * (float) (round % 2);
            if (round % 3 == 2) x[(size_t) V / 3] = x[(size_t) V - 1] = 25.f;   // a tie: the lower token
            // the last logits belong to other tokens, some to none
            const int base = round < 3 ? V : V / 3 + 1;
            std::vector<int32_t> more((size_t) (V - base) + 1);
            for (size_t i = 0; i < more.size(); ++i) more[i] = (rng() & 1) ? (int32_t) (1000000 + i) : -1;
            Dev<float> dx(x);
            Dev<int32_t> dm(more);
            // the row third among others of the same two parts
            std::vector<float> lo, hi;
            for (int r = 0; r < 3; ++r) {
                for (int i = 0; i < V; ++i) (i < base ? lo : hi).push_back(r == 2 ? x[(size_t) i] : x[(size_t) (V - 1 - i)] * 0.5f);
            }
            hi.push_back(0.f);
            const Dev<float> dlo(lo), dhi(hi);
            draft_pick(dlo.p, base, dhi.p, dm.p, V - base, 3, id.p, prob.p, scr.p, stream);
            const int32_t id3 = id.host()[2];
            const float prob3 = prob.host()[2];
            draft_pick(dx.p, base, dx.p + base, dm.p, V - base, 1, id.p, prob.p, scr.p, stream);
            id_ok = id_ok && id3 == id.host()[0] && prob3 == prob.host()[0];
            const auto owned = [&](int i) { return i < base || more[(size_t) (i - base)] >= 0; };
            int best = 0;
            for (int i = 1; i < V; ++i)
                if (owned(i) && x[(size_t) i] > x[(size_t) best]) best = i;
            double sum = 0;
            for (int i = 0; i < V; ++i)
                if (owned(i)) sum += std::exp((double) x[(size_t) i] - (double) x[(size_t) best]);
            id_ok = id_ok && id.host()[0] == (best < base ? best : more[(size_t) (best - base)]);
            worst = std::max(worst, std::abs(prob.host()[0] * sum - 1.0));
            if (V == 262144 && round == 0)
                bench("draft_pick", [&](int) { draft_pick(dx.p, V, nullptr, nullptr, 0, 1, id.p, prob.p, scr.p, stream); });
        }
    }
    check(id_ok, "draft_pick: each row's lowest best token, the same alone");
    {
        constexpr int W = 3072;
        const auto a = normals((size_t) 8 * W, 1.f, 61), b = normals((size_t) 8 * W, 1.f, 62);
        const std::vector<int32_t> from{5, 0, 7}, to{2, 6, 1};
        auto want = b;
        for (int i = 0; i < 3; ++i) std::copy_n(a.begin() + (std::ptrdiff_t) from[(size_t) i] * W, W, want.begin() + (std::ptrdiff_t) to[(size_t) i] * W);
        const Dev<float> da(a), db(b);
        const Dev<int32_t> df(from), dt(to);
        copy_rows(da.p, df.p, db.p, dt.p, 3, W, stream);
        const bool listed = same(db.host(), want);
        copy_rows(da.p, nullptr, db.p, nullptr, 8, W, stream);
        check(listed && same(db.host(), a), "copy_rows: the rows, the others untouched");
        bench("copy_rows", [&](int n) { copy_rows(da.p, nullptr, db.p, nullptr, std::min(n, 8), W, stream); });
    }
    check(worst < 1e-5, "draft_pick: its probability, relative error " + std::to_string(worst));

    constexpr int kRowBytes = 3168, kAll = 5000, kSlots = 4096, kNew = 700;
    std::vector<uint8_t> head((size_t) kAll * kRowBytes);
    for (uint8_t& b : head) b = (uint8_t) rng();
    std::vector<int32_t> slot((size_t) kSlots), ids((size_t) kSlots, -1);
    for (int i = 0; i < kSlots; ++i) slot[(size_t) i] = i;
    std::shuffle(slot.begin(), slot.end(), rng);
    int32_t* put = nullptr;
    ck(cudaHostAlloc(&put, (size_t) 2 * kSlots * 4, cudaHostAllocMapped), "host tokens");
    std::vector<uint8_t> want((size_t) kSlots * kRowBytes, 7);
    const Dev<uint8_t> dh(head), dr(want);
    const Dev<int32_t> di(ids);
    for (int i = 0; i < kSlots; ++i) put[i] = (int32_t) (rng() % kAll), put[kSlots + i] = slot[(size_t) i];
    for (int i = 0; i < kNew; ++i) {
        std::memcpy(want.data() + (size_t) slot[(size_t) i] * kRowBytes, head.data() + (size_t) put[i] * kRowBytes, kRowBytes);
        ids[(size_t) slot[(size_t) i]] = put[i];
    }
    head_rows(dh.p, kRowBytes, put, put + kSlots, kNew, dr.p, di.p, stream);
    ck(cudaStreamSynchronize(stream), "sync");
    check(same(dr.host(), want) && same(di.host(), ids), "head_rows: the tokens' rows and ids, the others untouched");
    if (timed) std::printf("    %d rows: head_rows %.1f us\n", kSlots, median_us([&] { head_rows(dh.p, kRowBytes, put, put + kSlots, kSlots, dr.p, di.p, stream); }));
    cudaFreeHost(put);
}

// The hand-off: a host thread answers each pair of an expert off the card with the row plus the expert's number, and each of
// one without its down rows with the number alone.
void doorbell() {
    constexpr int K = 10, E = 512, L = 768, LAYERS = 40;
    std::vector<unsigned long long> tab(2 * E, 1);   // up, then down rows
    for (int e = 0; e < E; e += 3) tab[(size_t) e] = tab[(size_t) E + e] = 0;
    for (int e = 1; e < E; e += 6) tab[(size_t) E + e] = 0;
    const auto answer = [&](const float* row, int e, int layer, int i) { return (tab[(size_t) e] ? 0.f : row[i]) + (float) e + (float) layer; };
    std::mt19937 rng(31);
    std::vector<int32_t> ids((size_t) R * K);
    const auto x = normals((size_t) R * L, 1.f, 32);
    MoeBell* bell = nullptr;
    float *xm = nullptr, *om = nullptr;
    int32_t* im = nullptr;
    const auto mapped = [](auto*& p, size_t n) { ck(cudaHostAlloc((void**) &p, n * sizeof(*p), cudaHostAllocMapped), "host alloc"); };
    mapped(bell, 1), mapped(xm, (size_t) R * L), mapped(om, (size_t) R * K * L), mapped(im, (size_t) R * K);
    *bell = MoeBell{};
    std::atomic<bool> stop{false};
    std::atomic<int> rings{0};
    std::thread host([&] {
        std::atomic_ref<uint32_t> ring(bell->ring), done(bell->done);
        while (!stop.load()) {
            const uint32_t w = ring.load(std::memory_order_acquire);
            if (!w) continue;
            const uint32_t ticket = *(volatile uint32_t*) &bell->ticket;
            ring.store(0);
            const int rows = (int) (w >> 16);
            for (int p = 0; p < rows * K; ++p)
                if (!tab[(size_t) E + im[p]])
                    for (int i = 0; i < L; ++i) om[(size_t) p * L + i] = answer(xm + (size_t) (p / K) * L, im[p], (int) (w >> 8 & 0xff), i);
            ++rings;
            done.store(ticket, std::memory_order_release);
        }
    });
    Dev<unsigned long long> dt(tab);
    Dev<float> dx(x), out((size_t) R * K * L);
    Dev<uint32_t> seq(1);
    bool ok = true;
    int want = 0;
    for (int l = 0; l < LAYERS; ++l) {
        const int rows = 1 + l % R;
        bool off = false;
        for (int p = 0; p < rows * K; ++p) {
            ids[(size_t) p] = (int32_t) (l % 5 == 4 ? 2 + 3 * (rng() % 170) : rng() % E);   // every fifth layer: all on the card
            off = off || !tab[(size_t) E + ids[(size_t) p]];
        }
        want += off;
        Dev<int32_t> di(ids);
        ck(cudaMemset(out.p, 0, out.n * 4), "memset");
        moe_ring(di.p, rows, K, E, dt.p, dx.p, L, l, xm, im, bell, seq.p, stream);
        moe_merge(di.p, rows, K, dt.p + E, om, out.p, L, bell, seq.p, true, stream);
        const auto o = out.host();
        for (int p = 0; p < rows * K; ++p)
            for (int i = 0; i < L; i += 97) {
                const int e = ids[(size_t) p];
                ok = ok && o[(size_t) p * L + i] == (tab[(size_t) E + e] ? 0.f : answer(x.data() + (size_t) (p / K) * L, e, l, i));
            }
    }
    check(ok && rings.load() == want, "doorbell: " + std::to_string(want) + " of " + std::to_string(LAYERS) + " layers rung, every row back in its place");
    std::atomic_ref<uint32_t>(bell->abort).store(1);
    stop.store(true);
    host.join();
    ids.assign(ids.size(), 0);
    Dev<int32_t> di(ids);
    moe_ring(di.p, 1, K, E, dt.p, dx.p, L, 0, xm, im, bell, seq.p, stream);
    moe_merge(di.p, 1, K, dt.p + E, om, out.p, L, bell, seq.p, true, stream);
    check(cudaStreamSynchronize(stream) == cudaSuccess, "doorbell: the abort word releases a wait nobody answers");
    for (void* p : {(void*) bell, (void*) xm, (void*) om, (void*) im}) cudaFreeHost(p);
}

// The hidden rows handed to the host: each entry of a group without down rows in its pair's row as Q8_0, the others untouched.
void hidden_rows() {
    constexpr int W = 4096, B = W / 32, kGroups = 50;
    std::mt19937 rng(33);
    std::vector<int32_t> start{0}, dst;
    std::vector<unsigned long long> down;
    for (int g = 0; g < kGroups; ++g) {
        start.push_back(start.back() + 1 + (int) (rng() % 5));
        down.push_back(rng() % 3 ? 1 : 0);
    }
    const int n = start.back();
    for (int i = 0; i < n; ++i) dst.push_back(i);
    std::shuffle(dst.begin(), dst.end(), rng);
    std::vector<uint8_t> h((size_t) n * B * 36);   // {scale, sum, codes}
    for (uint8_t& b : h) b = (uint8_t) rng();
    const size_t row = moe_hidden_row_bytes(W);
    uint8_t* to = nullptr;
    MoeBell* bell = nullptr;
    ck(cudaHostAlloc(&to, n * row, cudaHostAllocMapped), "host rows");
    ck(cudaHostAlloc(&bell, sizeof(MoeBell), cudaHostAllocMapped), "host bell");
    *bell = MoeBell{};
    std::memset(to, 0x5a, n * row);
    std::vector<uint8_t> want((size_t) n * row, 0x5a);
    for (int g = 0; g < kGroups; ++g)
        for (int e = start[(size_t) g]; !down[(size_t) g] && e < start[(size_t) g + 1]; ++e)
            for (int b = 0; b < B; ++b) {
                const uint8_t* from = h.data() + ((size_t) e * B + b) * 36;
                uint8_t* at = want.data() + (size_t) dst[(size_t) e] * row + (size_t) b * 34;
                std::memcpy(at, from, 2), std::memcpy(at + 2, from + 4, 32);
            }
    const Dev<uint8_t> dh(h);
    const Dev<int32_t> ds(start), dd(dst), ng(std::vector<int32_t>{kGroups});
    const Dev<unsigned long long> dn(down);
    const Dev<uint32_t> seq(std::vector<uint32_t>{41}), count(std::vector<uint32_t>{0});
    const auto run = [&] { moe_hidden(dn.p, ds.p, ng.p, dd.p, dh.p, W, to, bell, seq.p, count.p, stream); };
    run();
    ck(cudaStreamSynchronize(stream), "sync");
    check(row == (size_t) B * 34 && std::memcmp(to, want.data(), want.size()) == 0 && bell->hidden == 41 && count.host()[0] == 0,
          "moe_hidden: the rows of the experts without down rows, the others untouched, then the ticket");
    if (timed) std::printf("    %d rows of %d: moe_hidden %.1f us\n", n, W, median_us(run));
    cudaFreeHost(to), cudaFreeHost(bell);
}

// The image encoder's steps at its widths, on a grid of 6 x 4 patches.
void vision() {
    std::printf("image encoder\n");
    constexpr int gx = 6, gy = 4, n = gx * gy, V = 2048, H = 16, hd = V / H, F = 6144, patch = 14, pp = 3 * patch * patch;
    const auto rel = [](double got, double want, double floor) { return std::fabs(got - want) / (std::fabs(want) + floor); };

    std::vector<float> planar((size_t) n * pp);
    std::iota(planar.begin(), planar.end(), 0.f);
    Dev<float> d_planar(planar), d_rows(planar.size());
    v_patches(d_planar.p, gx, gy, patch, d_rows.p, stream);
    ck(cudaStreamSynchronize(stream), "v_patches");
    const auto rows = d_rows.host();
    bool ok = true;
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < gy * patch; ++y)
            for (int x = 0; x < gx * patch; ++x)
                ok = ok && rows[(size_t) (y / patch * gx + x / patch) * pp + (c * patch + y % patch) * patch + x % patch] ==
                               planar[((size_t) c * gy * patch + y) * gx * patch + x];
    check(ok, "v_patches: every pixel in its place");

    const auto x = normals((size_t) n * V, 3.f, 901), w = normals(V, 1.f, 902);
    Dev<float> d_x(x), d_w(w);
    Dev<uint16_t> d_h((size_t) n * V), d_u((size_t) n * V);
    v_rms_bf16(d_x.p, d_w.p, n, V, 1e-5f, d_h.p, stream);
    v_unfold2(d_h.p, gx, gy, V, d_u.p, stream);
    ck(cudaStreamSynchronize(stream), "v_rms_bf16");
    const auto h = d_h.host(), u = d_u.host();
    double worst = 0;
    for (int r = 0; r < n; ++r) {
        double ss = 0;
        for (int i = 0; i < V; ++i) ss += (double) x[(size_t) r * V + i] * x[(size_t) r * V + i];
        const double inv = 1.0 / std::sqrt(ss / V + 1e-5);
        for (int i = 0; i < V; ++i) worst = std::max(worst, rel(bf16(h[(size_t) r * V + i]), x[(size_t) r * V + i] * inv * w[i], 1e-30));
    }
    check(worst <= 1.0 / 250, "v_rms_bf16 " + sci(worst));
    ok = true;
    for (int y = 0; y < gy; ++y)
        for (int c = 0; c < gx; ++c)
            for (int i = 0; i < V; ++i)
                ok = ok && u[(size_t) (y / 2 * (gx / 2) + c / 2) * 4 * V + i * 4 + y % 2 * 2 + c % 2] == h[(size_t) (y * gx + c) * V + i];
    check(ok, "v_unfold2: every value in its place");

    // pair i of a head: the first half of the pairs turn by the row, the second by the column
    const auto qkv = normals((size_t) n * 3 * V, 1.f, 903);
    Dev<float> d_qkv(qkv);
    Dev<uint16_t> d_q((size_t) n * V), d_k((size_t) n * V), d_v((size_t) n * V);
    v_qkv_rope(d_qkv.p, n, gx, H, hd, 1e4f, d_q.p, d_k.p, d_v.p, stream);
    ck(cudaStreamSynchronize(stream), "v_qkv_rope");
    const std::vector<uint16_t> part[3] = {d_q.host(), d_k.host(), d_v.host()};
    Err rope;
    worst = 0;
    for (int r = 0; r < n; ++r)
        for (int p = 0; p < 3; ++p)
            for (int j = 0; j < V; j += 2) {
                const int i = j % hd / 2, m = i < hd / 4 ? 2 * i : 2 * (i - hd / 4) + 1;
                const double a = p == 2 ? 0 : (i < hd / 4 ? r / gx : r % gx) * std::pow(1e4, -2.0 * m / hd);
                const double v0 = qkv[((size_t) r * 3 + p) * V + j], v1 = qkv[((size_t) r * 3 + p) * V + j + 1];
                const double want[2] = {v0 * std::cos(a) - v1 * std::sin(a), v0 * std::sin(a) + v1 * std::cos(a)};
                for (int t = 0; t < 2; ++t) {
                    const double got = fp16(part[p][(size_t) r * V + j + t]);
                    rope.add(got, want[t]);
                    worst = std::max(worst, rel(got, want[t], 1e-2));
                }
            }
    check(worst <= 1.0 / 1000, "v_qkv_rope " + sci(worst) + ", overall " + sci(rope.rel()));

    const auto gu = normals((size_t) n * 2 * F, 2.f, 905);
    Dev<float> d_gu(gu);
    Dev<uint16_t> d_act((size_t) n * F), d_g((size_t) n * V);
    v_swiglu(d_gu.p, n, F, d_act.p, stream);
    v_gelu_bf16(d_x.p, (int64_t) n * V, d_g.p, stream);
    ck(cudaStreamSynchronize(stream), "v_swiglu");
    const auto act = d_act.host(), ge = d_g.host();
    worst = 0;
    for (int r = 0; r < n; ++r)
        for (int i = 0; i < F; ++i) {
            const float* gate = &gu[(size_t) r * 2 * F + i / 8 * 16 + i % 8];   // its value eight on
            worst = std::max(worst, rel(bf16(act[(size_t) r * F + i]), gate[0] * sigmoid(gate[0]) * gate[8], 1e-30));
        }
    check(worst <= 1.0 / 250, "v_swiglu " + sci(worst));
    worst = 0;
    for (size_t i = 0; i < ge.size(); ++i) {
        const double v = x[i];
        worst = std::max(worst, rel(bf16(ge[i]), 0.5 * v * (1 + std::tanh(std::sqrt(2 / 3.14159265358979323846) * (v + 0.044715 * v * v * v))), 1e-4));
    }
    check(worst <= 1.0 / 200, "v_gelu_bf16 " + sci(worst));

    Dev<float> d_e(normals((size_t) R * W, 1.f, 906)), d_st((size_t) R * kStreams * W);
    replicate_streams(d_e.p, R, W, d_st.p, stream);
    ck(cudaStreamSynchronize(stream), "replicate_streams");
    const auto e = d_e.host(), st = d_st.host();
    ok = true;
    for (int r = 0; r < R; ++r)
        for (int k = 0; k < kStreams; ++k) ok = ok && !std::memcmp(&st[((size_t) r * kStreams + k) * W], &e[(size_t) r * W], W * sizeof(float));
    check(ok, "replicate_streams: each row in every stream");
    bench("replicate_streams", [&](int T) { replicate_streams(d_e.p, T, W, d_st.p, stream); });

    if (!timed) return;
    // a picture of 32 x 32 cells
    constexpr int G = 64, P = G * G;
    Dev<float> big((size_t) P * 3 * V), pic((size_t) P * pp);
    Dev<uint16_t> a((size_t) P * V), b((size_t) P * V), c((size_t) P * V), pr((size_t) P * V);
    const auto line = [](const char* what, const std::function<void()>& call) { std::printf("    %-24s  %d patches %8.1f us\n", what, P, median_us(call)); };
    line("v_patches", [&] { v_patches(pic.p, G, G, patch, big.p, stream); });
    line("v_rms_bf16", [&] { v_rms_bf16(big.p, d_w.p, P, V, 1e-5f, a.p, stream); });
    line("v_qkv_rope", [&] { v_qkv_rope(big.p, P, G, H, hd, 1e4f, a.p, b.p, c.p, stream); });
    line("v_attention", [&] { v_attention(a.p, b.p, c.p, P, H, pr.p, stream); });
    line("v_swiglu, a quarter", [&] { v_swiglu(big.p, P / 4, F, a.p, stream); });
    line("v_unfold2", [&] { v_unfold2(a.p, G, G, V, b.p, stream); });
    line("v_gelu_bf16", [&] { v_gelu_bf16(big.p, (int64_t) P / 4 * W, b.p, stream); });
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--exclusive-cuda") && !qwada::test::claim_cuda()) return 1;
        timed = timed || !std::strcmp(argv[i], "--bench");
    }
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) return 77;
    ck(cudaStreamCreate(&stream), "stream");
    try {
        residual();
        gdp();
        sdsa(KvFmt::Fp8, 9000, "fp8");
        sdsa(KvFmt::Fp8, 40000, "fp8");
        sdsa(KvFmt::Int8, 3000, "int8");
        sdsa(KvFmt::Bf16, 3000, "bf16");
        selected_keys();
        fused_products();
        draft_picks();
        vision();
        vision_attention();
        vision_products();
        doorbell();
        hidden_rows();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mistral5_kernels_parity: %s\n", e.what());
        return 1;
    }
    std::printf("mistral5_kernels_parity: %d failures\n", failures);
    return failures != 0;
}
