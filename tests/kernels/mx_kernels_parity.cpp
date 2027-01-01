#include "../exclusive_cuda.hpp"
#include "mxfp4_layouts.hpp"

// The kernels of an MXFP4 / MXFP8 mixture-of-experts model against plain CPU references (GPU, synthetic, no model):
//
//     mx_kernels_parity [--exclusive-cuda] [--bench]
//
// 1. native_mxfp8_mmvq against the double-precision sum of the exact weights times the q8_1 values the GPU quantized; every
//    column of a call bitwise equal to its single-column call.
// 2. router_bf16 against a CPU router: the same experts, the weights within rounding; a token's bits alone and in a window.
// 3. rms_norm_rows and layernorm_rows against double precision.
// 4. moe_plan against a CPU grouping, then mxfp4_expert_up and mxfp4_expert_down over it against a double-precision expert, also
//    with some experts' down rows missing; an entry's bits
//    alone and in a group; the down rows on mostly zero hidden values against the exact sum.
// --bench: the time of each at the model's shapes.
#include "qwada/kernels/expert_plan.hpp"
#include "qwada/kernels/mxfp4_experts.hpp"
#include "qwada/kernels/native_mmvq.hpp"
#include "qwada/kernels/router.hpp"
#include "qwada/kernels/row_norm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace bk = qwada::kernels;

namespace {

int failures = 0;
cudaStream_t stream = nullptr;
void check(bool ok, const std::string& what) {
    std::printf("  %-84s %s\n", what.c_str(), ok ? "PASS" : "FAIL");
    failures += !ok;
}
void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "mx_kernels_parity: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

template <class T>
struct Dev {
    T* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)), "malloc"); }
    explicit Dev(const std::vector<T>& h) : Dev(h.size()) { ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload"); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    std::vector<T> host(size_t n, size_t at = 0) const {
        std::vector<T> h(n);
        ck(cudaMemcpy(h.data(), p + at, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return h;
    }
};

double half_to_double(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e == 0 ? std::ldexp((double) m, -24) : std::ldexp(1.0 + m / 1024.0, e - 15);
    return h & 0x8000 ? -v : v;
}
// The values a q8_1 row stands for.
std::vector<double> q8_1_values(const std::vector<uint8_t>& b, size_t n) {
    std::vector<double> v(n);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* blk = b.data() + i / 32 * 36;
        uint16_t d;
        std::memcpy(&d, blk, 2);
        v[i] = half_to_double(d) * (double) (int8_t) blk[4 + i % 32];
    }
    return v;
}
std::vector<float> normals(size_t n, float sd, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, sd);
    std::vector<float> v(n);
    for (float& f : v) f = nd(rng);
    return v;
}
double median_us(const std::function<void()>& call, int reps = 41) {
    std::vector<double> t;
    cudaEvent_t a, b;
    cudaEventCreate(&a), cudaEventCreate(&b);
    for (int i = 0; i < reps + 5; ++i) {
        cudaEventRecord(a, stream);
        for (int j = 0; j < 8; ++j) call();
        cudaEventRecord(b, stream);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        if (i >= 5) t.push_back(ms * 1000.0 / 8);
    }
    cudaEventDestroy(a), cudaEventDestroy(b);
    std::nth_element(t.begin(), t.begin() + t.size() / 2, t.end());
    return t[t.size() / 2];
}

// The quantizer takes 8 rows a call.
void quantize(const float* x, uint8_t* q, int n, int rows) {
    for (int t = 0; t < rows; t += 8)
        bk::native_quantize_q8_1(x + (size_t) t * n, q + (size_t) t * n / 32 * 36, n, std::min(8, rows - t), stream);
}

// ---- MXFP8
double e4m3(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return c & 0x80 ? -v : v;
}
std::vector<uint8_t> mxfp8_matrix(int rows, int cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> b((size_t) rows * cols / 128 * 132);
    for (size_t i = 0; i < b.size(); ++i) {
        if (i % 132 < 4) b[i] = (uint8_t) (116 + rng() % 8);
        else if (b[i] = (uint8_t) rng(); (b[i] & 0x7f) == 0x7f) b[i] = 0x38;
    }
    return b;
}

void mxfp8(int n_in, int n_out) {
    constexpr int T = 17;
    const auto w = mxfp8_matrix(n_out, n_in, 1);
    const auto x = normals((size_t) T * n_in, 1.f, 2);
    const size_t col = (size_t) n_in / 32 * 36;
    Dev<uint8_t> dw(w), dq(T * col);
    Dev<float> dx(x), dy((size_t) T * n_out), dz((size_t) T * n_out);
    quantize(dx.p, dq.p, n_in, T);
    for (int t = 0; t < T; ++t) bk::native_mxfp8_mmvq(dw.p, dq.p + t * col, dz.p + (size_t) t * n_out, n_in, n_out, 1, stream);
    const auto one = dz.host((size_t) T * n_out);
    bool same = true;
    for (int n : {2, 8, 9, 16, 17}) {
        bk::native_mxfp8_mmvq(dw.p, dq.p, dy.p, n_in, n_out, n, stream);
        same = same && std::memcmp(dy.host((size_t) n * n_out).data(), one.data(), (size_t) n * n_out * 4) == 0;
    }
    const auto xv = q8_1_values(dq.host(T * col), (size_t) T * n_in);
    double worst = 0;
    std::vector<double> wv((size_t) n_in);
    for (int r = 0; r < n_out; r += std::max(1, n_out / 64)) {
        const uint8_t* row = w.data() + (size_t) r * n_in / 128 * 132;
        for (int i = 0; i < n_in; ++i)
            wv[(size_t) i] = e4m3(row[i / 128 * 132 + 4 + i % 128]) * std::ldexp(1.0, row[i / 128 * 132 + i % 128 / 32] - 127);
        for (int t = 0; t < T; t += 4) {
            double s = 0, mag = 0;
            for (int i = 0; i < n_in; ++i) {
                const double p = wv[(size_t) i] * xv[(size_t) t * n_in + i];
                s += p, mag += std::fabs(p);
            }
            worst = std::max(worst, std::fabs(s - one[(size_t) t * n_out + r]) / mag);
        }
    }
    const std::string s = "mxfp8 [" + std::to_string(n_out) + " x " + std::to_string(n_in) + "]";
    check(worst < 0x1p-20, s + " against double precision, worst " + std::to_string(worst * 1e9) + "e-9");
    check(same, s + " columns bitwise their own calls");
}

// ---- router
float bf(uint16_t u) {
    const uint32_t b = (uint32_t) u << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
std::vector<uint16_t> bf16s(const std::vector<float>& v) {
    std::vector<uint16_t> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        uint32_t b;
        std::memcpy(&b, &v[i], 4);
        o[i] = (uint16_t) (b >> 16);
    }
    return o;
}
void router(int n_embd) {
    constexpr int T = 16, E = 512, K = 10;
    const auto g = bf16s(normals((size_t) E * n_embd, 0.02f, 3));
    const auto x = normals((size_t) T * n_embd, 1.f, 4), bias = normals(E, 0.05f, 5);
    bk::RouterArgs a;
    a.n_expert = E, a.n_embd = n_embd, a.k = K, a.weight_scale = 3.16f;
    Dev<uint16_t> dg(g);
    Dev<float> dx(x), db(bias), dl((size_t) T * E), dw((size_t) T * K);
    Dev<int32_t> di((size_t) T * K);
    bk::router_bf16(dx.p, dg.p, db.p, T, a, dl.p, di.p, dw.p, stream);
    const auto ids = di.host((size_t) T * K);
    const auto wt = dw.host((size_t) T * K);
    bool pick = true, same = true;
    double worst = 0;
    for (int t = 0; t < T; ++t) {
        std::vector<double> s(E);
        std::vector<int> o(E);
        for (int e = 0; e < E; ++e) {
            double v = 0;
            for (int i = 0; i < n_embd; ++i) v += (double) bf(g[(size_t) e * n_embd + i]) * x[(size_t) t * n_embd + i];
            s[(size_t) e] = 1.0 / (1.0 + std::exp(-v)), o[(size_t) e] = e;
        }
        std::stable_sort(o.begin(), o.end(), [&](int p, int q) { return s[p] + bias[p] > s[q] + bias[q]; });
        double sum = 0;
        for (int j = 0; j < K; ++j) sum += s[o[j]];
        for (int j = 0; j < K; ++j) {
            pick = pick && ids[(size_t) t * K + j] == o[j];
            worst = std::max(worst, std::fabs(wt[(size_t) t * K + j] - s[o[j]] / sum * 3.16));
        }
        bk::router_bf16(dx.p + (size_t) t * n_embd, dg.p, db.p, 1, a, dl.p, di.p, dw.p, stream);
        same = same && std::memcmp(di.host(K).data(), ids.data() + t * K, K * 4) == 0 &&
               std::memcmp(dw.host(K).data(), wt.data() + t * K, K * 4) == 0;
    }
    check(pick && worst < 1e-5, "router [512 x " + std::to_string(n_embd) + "] experts and weights, worst " + std::to_string(worst));
    check(same, "router: a token alone has its window's bits");
}

// ---- norms
void norms(int n) {
    constexpr int T = 5;
    const auto x = normals((size_t) T * n, 3.f, 6), w = normals(n, 1.f, 7), b = normals(n, 1.f, 8);
    Dev<float> dx(x), dw(w), db(b), dr((size_t) T * n), dl((size_t) T * n);
    bk::rms_norm_rows(dx.p, dw.p, T, n, 1e-5f, dr.p, stream);
    bk::layernorm_rows(dx.p, dw.p, db.p, T, n, 1e-6f, dl.p, stream);
    const auto r = dr.host((size_t) T * n), l = dl.host((size_t) T * n);
    double er = 0, el = 0;
    for (int t = 0; t < T; ++t) {
        double ss = 0, m = 0, var = 0;
        const float* xr = x.data() + (size_t) t * n;
        for (int i = 0; i < n; ++i) ss += (double) xr[i] * xr[i], m += xr[i];
        m /= n;
        for (int i = 0; i < n; ++i) var += (xr[i] - m) * (xr[i] - m);
        for (int i = 0; i < n; ++i) {
            er = std::max(er, std::fabs(r[(size_t) t * n + i] - xr[i] / std::sqrt(ss / n + 1e-5) * w[(size_t) i]));
            el = std::max(el, std::fabs(l[(size_t) t * n + i] - ((xr[i] - m) / std::sqrt(var / n + 1e-6) * w[(size_t) i] + b[(size_t) i])));
        }
    }
    check(er < 1e-5 && el < 1e-5, "row norms of " + std::to_string(n) + ", worst " + std::to_string(std::max(er, el)));
}

// ---- experts
constexpr int kEmbd = 768, kFF = 4096, kK = 10, kE = 512;
constexpr size_t kDownRow = (size_t) kFF / 32 * 17;
constexpr float kCap = 30.f;
double e2m1(int c) {
    const int e = (c >> 1) & 3, m = c & 1;
    const double v = e == 0 ? m * 0.5 : std::ldexp(1.0 + m / 2.0, e - 1);
    return c & 8 ? -v : v;
}
double weight(const uint8_t* row, int i) {
    const uint8_t* b = row + i / 32 * 17;
    const int j = i % 32;
    return e2m1(j < 16 ? b[1 + j] & 15 : b[1 + j - 16] >> 4) * std::ldexp(1.0, b[0] - 127);
}

struct Experts {
    bk::Mxfp4ExpertLayout L = bk::mxfp4_expert_layout(kEmbd, kFF, kCap);
    int n;
    std::vector<uint8_t> h;   // the down rows by rows
    Dev<uint8_t> d;
    explicit Experts(int count) : n(count), h(make(L, count)), d(arranged(L, h)) {}
    static std::vector<uint8_t> make(const bk::Mxfp4ExpertLayout& L, int count) {
        std::mt19937 rng(9);
        std::vector<uint8_t> b(L.bytes * count);
        for (size_t i = 0; i < b.size(); ++i) {
            const size_t in = i % L.bytes;
            b[i] = in % 17 == 0 ? (uint8_t) ((in < L.down_off ? 121 : 114) + rng() % 5) : (uint8_t) rng();
        }
        return b;
    }
    static std::vector<uint8_t> arranged(const bk::Mxfp4ExpertLayout& L, std::vector<uint8_t> b) {
        const std::vector<uint8_t> rows = b;
        for (size_t at = 0; at < b.size(); at += L.bytes) {
            qwada::test::mxfp4_in_units(rows.data() + at, kEmbd, kFF, b.data() + at);
            qwada::test::mxfp4_by_columns(rows.data() + at + L.down_off, kFF, kEmbd, b.data() + at + L.down_off);
        }
        return b;
    }
};

struct Plan {
    Dev<unsigned long long> ptr;
    Dev<int32_t> start, ng, dst, tok;
    explicit Plan(int n) : ptr(2 * (size_t) n), start(n + 2), ng(1), dst(n), tok(n) {}
};

// The groups of `cap` rows' plan through both halves.
void grouped(const Experts& x, const Plan& p, int cap, const uint8_t* q, uint8_t* scratch, float* out, int64_t grid = 0) {
    const int n = cap * kK;
    bk::mxfp4_expert_up(x.L, p.ptr.p, p.start.p, p.ng.p, p.tok.p, n, n, cap, q, scratch, stream, grid);
    bk::mxfp4_expert_down(x.L, p.ptr.p + n, p.start.p, p.ng.p, p.dst.p, n, n, cap, scratch, out, stream, grid);
}

void experts(const Experts& x) {
    constexpr int T = 11;
    std::mt19937 rng(10);
    std::vector<int32_t> ids((size_t) T * kK);
    std::vector<unsigned long long> blobs(2 * kE, 0);
    std::vector<int> of(kE, -1);
    for (int i = 0; i < x.n; ++i) {   // the experts on the card, spread over the layer
        const int e = i * 37 % kE;
        of[(size_t) e] = i;
        blobs[(size_t) e] = (unsigned long long) (x.d.p + (size_t) i * x.L.bytes);
        blobs[(size_t) kE + e] = blobs[(size_t) e] + x.L.down_off;
    }
    for (int t = 0; t < T; ++t)   // distinct a row; the first slot shared by every row, a few off the card
        for (int j = 0; j < kK; ++j) ids[(size_t) t * kK + j] = j == 0 ? 0 : (j < 8 ? ((int) (rng() % 2) + 2 * j) * 37 % kE : 5 + j);
    const auto in = normals((size_t) T * kEmbd, 1.f, 11);
    const int n = T * kK;
    Dev<int32_t> di(ids);
    Dev<unsigned long long> db(blobs);
    Dev<float> dx(in), out((size_t) n * kEmbd), alone((size_t) n * kEmbd);
    const size_t col = (size_t) kEmbd / 32 * 36;
    Dev<uint8_t> dq(T * col), scratch(bk::mxfp4_expert_scratch_bytes(x.L, n));
    quantize(dx.p, dq.p, kEmbd, T);
    Plan p(n);
    bk::moe_plan(di.p, T, kK, kE, db.p, p.ptr.p, p.start.p, p.ng.p, p.dst.p, p.tok.p, stream, 2);
    const int ng = p.ng.host(1)[0];
    const auto start = p.start.host((size_t) ng + 1), dst = p.dst.host(n), tok = p.tok.host(n);
    const auto ptr = p.ptr.host(2 * (size_t) n);
    std::vector<std::vector<int>> want(kE);
    for (int i = 0; i < n; ++i)
        if (blobs[(size_t) ids[(size_t) i]]) want[(size_t) ids[(size_t) i]].push_back(i);
    bool ok = start[0] == 0;
    int g = 0;
    for (int e = 0; e < kE; ++e) {
        if (want[(size_t) e].empty()) continue;
        ok = ok && g < ng && ptr[(size_t) g] == blobs[(size_t) e] && ptr[(size_t) n + g] == blobs[(size_t) kE + e] && start[(size_t) g + 1] - start[(size_t) g] == (int) want[(size_t) e].size();
        for (size_t i = 0; ok && i < want[(size_t) e].size(); ++i) {
            const size_t at = (size_t) start[(size_t) g] + i;
            ok = dst[at] == want[(size_t) e][i] && tok[at] == dst[at] / kK;
        }
        ++g;
    }
    check(ok && g == ng, "moe_plan: " + std::to_string(ng) + " groups of " + std::to_string(start[(size_t) ng]) + " entries as the CPU groups them");

    const auto run = [&](float* o, int64_t grid) {
        ck(cudaMemset(o, 0, (size_t) n * kEmbd * 4), "memset");
        grouped(x, p, T, dq.p, scratch.p, o, grid);
    };
    run(out.p, 0);
    const auto y = out.host((size_t) n * kEmbd);
    run(out.p, 6);
    check(std::memcmp(out.host(y.size()).data(), y.data(), y.size() * 4) == 0, "experts: the same bits at another launch shape");
    bool same = true;
    ck(cudaMemset(alone.p, 0, (size_t) n * kEmbd * 4), "memset");
    for (int cap : {1, 4})
        for (int t = 0; t + cap <= T; t += cap) {   // the rows alone and in fours, on the narrower kernels
            bk::moe_plan(di.p + t * kK, cap, kK, kE, db.p, p.ptr.p, p.start.p, p.ng.p, p.dst.p, p.tok.p, stream, 2);
            grouped(x, p, cap, dq.p + t * col, scratch.p, alone.p + (size_t) t * kK * kEmbd);
            const size_t at = (size_t) t * kK * kEmbd, len = (size_t) cap * kK * kEmbd;
            same = same && std::memcmp(alone.host(len, at).data(), y.data() + at, len * 4) == 0;
        }
    check(same, "experts: a row alone and in fours has its window's bits");

    std::vector<unsigned long long> some = blobs;
    for (int e = 0; e < kE; e += 2) some[(size_t) kE + e] = 0;
    const Dev<unsigned long long> ds(some);
    bk::moe_plan(di.p, T, kK, kE, ds.p, p.ptr.p, p.start.p, p.ng.p, p.dst.p, p.tok.p, stream, 2);
    run(out.p, 0);
    const auto part = out.host(y.size());
    const std::vector<float> none(kEmbd, 0.f);
    same = true;
    for (int i = 0; i < n; ++i)
        same = same && std::memcmp(part.data() + (size_t) i * kEmbd, some[(size_t) kE + ids[(size_t) i]] ? y.data() + (size_t) i * kEmbd : none.data(), kEmbd * 4) == 0;
    check(same, "experts: without some experts' down rows, the others' bits and those rows untouched");

    const auto xv = q8_1_values(dq.host(T * col), (size_t) T * kEmbd);
    double num = 0, den = 0;
    for (int i : {0, 1, 7, 53, n - 7}) {
        const int e = of[(size_t) ids[(size_t) i]], t = i / kK;
        if (e < 0) continue;
        const uint8_t* blob = x.h.data() + (size_t) e * x.L.bytes;
        std::vector<double> h(kFF);
        for (int r = 0; r < kFF; ++r) {
            double s = 0;
            for (int c = 0; c < kEmbd; ++c) s += weight(blob + (size_t) r * x.L.up_row, c) * xv[(size_t) t * kEmbd + c];
            s = std::max(kCap * std::tanh(s / kCap), 0.0);
            h[(size_t) r] = s * s;
        }
        for (int r = 0; r < kEmbd; ++r) {
            double s = 0;
            for (int c = 0; c < kFF; ++c) s += weight(blob + x.L.down_off + (size_t) r * kDownRow, c) * h[(size_t) c];
            const double d = s - y[(size_t) i * kEmbd + r];
            num += d * d, den += s * s;
        }
    }
    const double rel = std::sqrt(num / den);
    check(den > 0 && rel < 0.02, "experts against double precision (int8 activations between), relative " + std::to_string(rel));
}

// The down rows on hidden values of which most are zero, as the model's are, against the exact sum.
void down_rows(const Experts& x, bool timed) {
    std::mt19937 rng(31);
    for (int t : {1, 2, 4, 7, 8, 11}) {
        const int n = t * kK;
        std::vector<int32_t> ids((size_t) n);
        for (int r = 0; r < t; ++r)
            for (int j = 0; j < kK; ++j) ids[(size_t) r * kK + j] = (int) (rng() % (x.n / kK)) * kK + j;
        std::vector<unsigned long long> tab(2 * kE);
        for (int e = 0; e < kE; ++e)
            tab[(size_t) e] = (unsigned long long) (x.d.p + (size_t) (e % x.n) * x.L.bytes), tab[(size_t) kE + e] = tab[(size_t) e] + x.L.down_off;
        const Dev<int32_t> di(ids);
        const Dev<unsigned long long> db(tab);
        const Dev<float> f(normals((size_t) t * kEmbd, 1.f, 32)), out((size_t) n * kEmbd);
        const Dev<uint8_t> q((size_t) t * kEmbd / 32 * 36), scratch(bk::mxfp4_expert_scratch_bytes(x.L, n));
        quantize(f.p, q.p, kEmbd, t);
        Plan p(n);
        bk::moe_plan(di.p, t, kK, kE, db.p, p.ptr.p, p.start.p, p.ng.p, p.dst.p, p.tok.p, stream, 2);
        bk::mxfp4_expert_up(x.L, p.ptr.p, p.start.p, p.ng.p, p.tok.p, n, n, t, q.p, scratch.p, stream);
        const size_t hb = (size_t) n * kFF / 32 * 36;
        auto* hq = static_cast<uint8_t*>(const_cast<void*>(bk::mxfp4_expert_hidden(x.L, n, scratch.p)));
        std::vector<uint8_t> hid(hb);
        ck(cudaStreamSynchronize(stream), "sync");
        ck(cudaMemcpy(hid.data(), hq, hb, cudaMemcpyDeviceToHost), "hidden");
        for (size_t i = 0; i < hb; ++i)
            if (i % 36 >= 4 && rng() % 6) hid[i] = 0;
        ck(cudaMemcpy(hq, hid.data(), hb, cudaMemcpyHostToDevice), "hidden");
        const auto down = [&] { bk::mxfp4_expert_down(x.L, p.ptr.p + n, p.start.p, p.ng.p, p.dst.p, n, n, t, scratch.p, out.p, stream); };
        down();
        const auto y = out.host((size_t) n * kEmbd);
        const auto dst = p.dst.host(n);
        const auto h = q8_1_values(hid, (size_t) n * kFF);
        double worst = 0;
        for (int i : {0, n / 2, n - 1}) {
            const uint8_t* rows = x.h.data() + (size_t) (ids[(size_t) dst[(size_t) i]] % x.n) * x.L.bytes + x.L.down_off;
            for (int r = 0; r < kEmbd; ++r) {
                double s = 0, size = 0;
                for (int c = 0; c < kFF; ++c) {
                    const double v = weight(rows + (size_t) r * kDownRow, c) * h[(size_t) i * kFF + c];
                    s += v, size += std::fabs(v);
                }
                worst = std::max(worst, std::fabs(s - y[(size_t) dst[(size_t) i] * kEmbd + r]) / (size + 1e-30));
            }
        }
        check(worst < 1e-6, "experts, " + std::to_string(t) + " rows: the down rows on mostly zero hidden values, worst " + std::to_string(worst * 1e6) + "e-6");
        if (timed) std::printf("    down %.1f us\n", median_us(down));
    }
}

// ---- the model's shapes
void bench(const Experts& x) {
    std::printf("bench (GPU time a call, warm)\n");
    for (auto [o, i] : {std::pair{18432, 3072}, {3072, 1536}, {4096, 3072}, {3072, 4096}, {262144, 3072}}) {
        Dev<uint8_t> w(mxfp8_matrix(o, i, 1)), q(16 * (size_t) i / 32 * 36);
        Dev<float> f(normals((size_t) 16 * i, 1.f, 2)), y((size_t) 16 * o);
        quantize(f.p, q.p, i, 16);
        std::printf("  mxfp8 [%6d x %4d] ", o, i);
        for (int t : {1, 4, 8, 16})
            std::printf("  T=%-2d %7.1f us", t, median_us([&] { bk::native_mxfp8_mmvq(w.p, q.p, y.p, i, o, t, stream); }));
        std::printf("   (%.2f TB/s at T=1)\n", (double) o * i / 128 * 132 / median_us([&] { bk::native_mxfp8_mmvq(w.p, q.p, y.p, i, o, 1, stream); }) / 1e6);
    }
    std::mt19937 rng(12);
    std::vector<unsigned long long> blobs(2 * kE);
    for (int e = 0; e < kE; ++e) {
        blobs[(size_t) e] = (unsigned long long) (x.d.p + (size_t) (e % x.n) * x.L.bytes);
        blobs[(size_t) kE + e] = blobs[(size_t) e] + x.L.down_off;
    }
    Dev<unsigned long long> db(blobs);
    Dev<uint16_t> gate(bf16s(normals((size_t) kE * 3072, 0.02f, 3)));
    for (int t : {1, 4, 8, 16}) {
        const int n = t * kK;
        std::vector<int32_t> ids((size_t) n);
        for (int r = 0; r < t; ++r)
            for (int j = 0; j < kK; ++j) ids[(size_t) r * kK + j] = (int) (rng() % (x.n / kK)) * kK + j;
        Dev<int32_t> di(ids);
        Dev<float> f(normals((size_t) t * 3072, 1.f, 2)), out((size_t) n * kEmbd), lg((size_t) t * kE), wt(n), nr((size_t) t * 3072);
        Dev<int32_t> pick(n);
        Dev<uint8_t> q((size_t) t * kEmbd / 32 * 36), scratch(bk::mxfp4_expert_scratch_bytes(x.L, n));
        quantize(f.p, q.p, kEmbd, t);
        Plan p(n);
        bk::RouterArgs a;
        a.n_embd = 3072;
        const double pl = median_us([&] { bk::moe_plan(di.p, t, kK, kE, db.p, p.ptr.p, p.start.p, p.ng.p, p.dst.p, p.tok.p, stream, 2); });
        const double ex = median_us([&] { grouped(x, p, t, q.p, scratch.p, out.p); });
        const double ro = median_us([&] { bk::router_bf16(f.p, gate.p, nullptr, t, a, lg.p, pick.p, wt.p, stream); });
        const double no = median_us([&] { bk::rms_norm_rows(f.p, f.p, t, 3072, 1e-5f, nr.p, stream); });
        const int groups = p.ng.host(1)[0];
        std::printf("  T=%-2d experts %7.1f us (%d on the card, %.2f TB/s)   plan %.1f us   router %.1f us   rms norm %.1f us\n", t, ex,
                    groups, (double) groups * x.L.bytes / ex / 1e6, pl, ro, no);
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool timed = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--exclusive-cuda") && !qwada::test::claim_cuda()) return 1;
        timed = timed || !std::strcmp(argv[i], "--bench");
    }
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) return 77;
    ck(cudaStreamCreate(&stream), "stream");
    try {
        mxfp8(128, 16), mxfp8(1536, 3072), mxfp8(3072, 4096), mxfp8(4096, 3072), mxfp8(3072, 256);
        router(3072), router(768);
        norms(3072), norms(128), norms(8192);
        const Experts x(400);
        experts(x);
        down_rows(x, timed);
        if (timed) bench(x);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mx_kernels_parity: %s\n", e.what());
        return 1;
    }
    std::printf("mx_kernels_parity: %d failures\n", failures);
    return failures != 0;
}
