#include "../exclusive_cuda.hpp"
#include "../kernels/mxfp4_layouts.hpp"

// The prompt path's MXFP4 experts (GPU, synthetic, no model):
//
//     mx_prompt_parity [--exclusive-cuda] [--bench]
//
// 1. the grouping against a CPU grouping, skewed choices included;
// 2. the experts against a double-precision expert with the int8 rounding of both activations done on the CPU, and against
//    the decode path's kernel on the same rows; a row's bits do not depend on the rows beside it, nor on a run that has only
//    some of the experts' addresses.
// 3. mxfp8_bf16: every code at scales over the range BF16 holds, exactly.
// --bench: the time at a prompt chunk's shape.
#include "qwada/kernels/dequant_bf16.hpp"
#include "qwada/kernels/expert_plan.hpp"
#include "qwada/kernels/mxfp4_experts.hpp"
#include "qwada/kernels/native_mmvq.hpp"
#include "qwada/prefill/moe_mxfp4.hpp"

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
namespace mx = qwada::prefill::mxfp4;

namespace {

int failures = 0;
cudaStream_t stream = nullptr;
void check(bool ok, const std::string& what) {
    std::printf("  %-96s %s\n", what.c_str(), ok ? "PASS" : "FAIL");
    failures += !ok;
}
void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "mx_prompt_parity: %s: %s\n", what, cudaGetErrorString(e));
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
        ck(cudaStreamSynchronize(stream), "sync");
        ck(cudaMemcpy(h.data(), p + at, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return h;
    }
};
std::vector<float> normals(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd;
    std::vector<float> v(n);
    for (float& f : v) f = nd(rng);
    return v;
}

constexpr int kEmbd = 768, kFF = 4096, kK = 10;
constexpr float kCap = 30.f;
const bk::Mxfp4ExpertLayout L = bk::mxfp4_expert_layout(kEmbd, kFF, kCap);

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
std::vector<uint8_t> make_blobs(int count) {   // both halves by rows
    std::mt19937 rng(9);
    std::vector<uint8_t> b(L.bytes * count);
    for (size_t i = 0; i < b.size(); ++i) {
        const size_t in = i % L.bytes;
        b[i] = in % 17 == 0 ? (uint8_t) ((in < L.down_off ? 121 : 114) + rng() % 5) : (uint8_t) rng();
    }
    return b;
}
std::vector<uint8_t> arranged(std::vector<uint8_t> b) {
    const std::vector<uint8_t> rows = b;
    for (size_t at = 0; at < b.size(); at += L.bytes) {
        qwada::test::mxfp4_in_units(rows.data() + at, kEmbd, kFF, b.data() + at);
        qwada::test::mxfp4_by_columns(rows.data() + at + L.down_off, kFF, kEmbd, b.data() + at + L.down_off);
    }
    return b;
}
// The int8 rounding of a block of 32 values, in place.
void round_block(double* v) {
    float am = 0;
    for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs((float) v[i]));
    const float d = am / 127.0f;
    for (int i = 0; i < 32; ++i) v[i] = d > 0 ? (double) d * std::nearbyint((float) v[i] / d) : 0.0;
}

// `rows` rows of kK distinct experts, a power law over n_expert.
std::vector<int32_t> choices(int rows, int n_expert, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(0, 1);
    std::vector<int32_t> ids;
    for (int r = 0; r < rows; ++r) {
        std::vector<int32_t> row;
        while ((int) row.size() < kK) {
            const int e = std::min(n_expert - 1, (int) (n_expert * std::pow(u(rng), 2.0)));
            if (std::find(row.begin(), row.end(), e) == row.end()) row.push_back(e);
        }
        ids.insert(ids.end(), row.begin(), row.end());
    }
    return ids;
}

// The table of each expert's up and down rows in its blob.
std::vector<unsigned long long> halves(int E, const std::function<const uint8_t*(int)>& blob) {
    std::vector<unsigned long long> tab(2 * (size_t) E);
    for (int e = 0; e < E; ++e) tab[(size_t) e] = (unsigned long long) blob(e), tab[(size_t) E + e] = tab[(size_t) e] + L.down_off;
    return tab;
}

struct Run {
    Dev<uint8_t> scratch, lat, hidden;
    Dev<int32_t> pair, tok;
    Run(int rows, int E) : scratch(mx::group_bytes((int64_t) rows * kK, E)), lat(mx::act_bytes(rows, kEmbd)),
                           hidden(mx::act_bytes((int64_t) rows * kK, kFF)), pair((size_t) rows * kK), tok((size_t) rows * kK) {}
    void go(const float* x, const int32_t* ids, int rows, const unsigned long long* blobs, int E, float* out) {
        const int64_t n = (int64_t) rows * kK;
        mx::quantize_act(x, rows, kEmbd, lat.p, stream);
        mx::group(ids, n, kK, E, scratch.p, pair.p, tok.p, stream);
        mx::experts({kEmbd, kFF, kCap}, blobs, E, n, scratch.p, pair.p, tok.p, lat.p, hidden.p, out, stream);
    }
};

void parity(int rows, int E, int blobs) {
    const std::string s = std::to_string(rows) + " rows over " + std::to_string(E) + " experts: ";
    const auto h = make_blobs(blobs);
    const Dev<uint8_t> d(arranged(h));
    auto tab = halves(E, [&](int e) { return d.p + (size_t) (e * 7 % blobs) * L.bytes; });
    const auto ids = choices(rows, E, 3);
    const auto x = normals((size_t) rows * kEmbd, 4);
    const int n = rows * kK;
    const Dev<unsigned long long> dt(tab);
    const Dev<int32_t> di(ids);
    const Dev<float> dx(x), out((size_t) n * kEmbd);
    Run r(rows, E);
    r.go(dx.p, di.p, rows, dt.p, E, out.p);
    const auto pair = r.pair.host(n), tok = r.tok.host(n);
    std::vector<uint8_t> seen((size_t) n, 0);
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        ok = ok && pair[i] >= 0 && pair[i] < n && !seen[(size_t) pair[i]]++ && tok[i] == pair[i] / kK;
        ok = ok && (i == 0 || ids[(size_t) pair[i]] >= ids[(size_t) pair[i - 1]]);
    }
    std::vector<int32_t> want((size_t) E, 0), got((size_t) E);
    for (const int32_t e : ids) ++want[(size_t) e];
    const auto head = r.scratch.host((size_t) E * 4);
    std::memcpy(got.data(), head.data(), head.size());
    check(ok && got == want, s + "every pair once, by expert, and their counts");
    const auto y = out.host((size_t) n * kEmbd);

    double num = 0, den = 0;
    for (int i : {0, 1, n / 3, n / 2 + 3, n - 1}) {
        const uint8_t* blob = h.data() + (size_t) (ids[(size_t) i] * 7 % blobs) * L.bytes;
        std::vector<double> xv(x.begin() + (size_t) (i / kK) * kEmbd, x.begin() + (size_t) (i / kK + 1) * kEmbd), hv(kFF);
        for (int b = 0; b < kEmbd; b += 32) round_block(xv.data() + b);
        for (int f = 0; f < kFF; ++f) {
            double v = 0;
            for (int c = 0; c < kEmbd; ++c) v += weight(blob + (size_t) f * L.up_row, c) * xv[(size_t) c];
            v = std::max(kCap * std::tanh(v / kCap), 0.0);
            hv[(size_t) f] = v * v;
        }
        for (int b = 0; b < kFF; b += 32) round_block(hv.data() + b);
        for (int o = 0; o < kEmbd; ++o) {
            double v = 0;
            for (int c = 0; c < kFF; ++c) v += weight(blob + L.down_off + (size_t) o * (kFF / 32 * 17), c) * hv[(size_t) c];
            const double e = v - y[(size_t) i * kEmbd + o];
            num += e * e, den += v * v;
        }
    }
    const double rel = std::sqrt(num / den);
    check(den > 0 && rel < 1e-4, s + "against double precision, relative " + std::to_string(rel));

    // the decode path's kernel over the last rows
    const int T = std::min(rows, 16), t0 = rows - T, m = T * kK;
    Dev<uint8_t> q((size_t) T * kEmbd / 32 * 36), scr(bk::mxfp4_expert_scratch_bytes(L, m));
    for (int t = 0; t < T; t += 8)
        bk::native_quantize_q8_1(dx.p + (size_t) (t0 + t) * kEmbd, q.p + (size_t) t * kEmbd / 32 * 36, kEmbd, std::min(8, T - t), stream);
    Dev<unsigned long long> ptr(2 * (size_t) m);
    Dev<int32_t> start((size_t) m + 2), ng(1), dst(m), etok(m);
    Dev<float> o2((size_t) m * kEmbd);
    bk::moe_plan(di.p + (size_t) t0 * kK, T, kK, E, dt.p, ptr.p, start.p, ng.p, dst.p, etok.p, stream, 2);
    bk::mxfp4_expert_up(L, ptr.p, start.p, ng.p, etok.p, m, m, T, q.p, scr.p, stream);
    bk::mxfp4_expert_down(L, ptr.p + m, start.p, ng.p, dst.p, m, m, T, scr.p, o2.p, stream);
    const auto z = o2.host((size_t) m * kEmbd);
    num = den = 0;
    for (size_t i = 0; i < z.size(); ++i) {
        const double a = y[(size_t) t0 * kK * kEmbd + i], b = z[i];
        num += (a - b) * (a - b), den += b * b;
    }
    check(std::sqrt(num / den) < 0.01, s + "against the decode kernel, relative " + std::to_string(std::sqrt(num / den)));

    const Dev<float> alone((size_t) m * kEmbd);
    Run one(T, E);
    one.go(dx.p + (size_t) t0 * kEmbd, di.p + (size_t) t0 * kK, T, dt.p, E, alone.p);
    check(std::memcmp(alone.host((size_t) m * kEmbd).data(), y.data() + (size_t) t0 * kK * kEmbd, (size_t) m * kEmbd * 4) == 0,
          s + "the last rows alone have the same bits");

    // two runs, each with the down rows of half the experts, the second without some of the others' up rows either
    std::vector<unsigned long long> half[2] = {tab, tab};
    for (int e = 0; e < E; ++e) half[e / 3 % 2][(size_t) E + e] = 0;
    for (int e = 3; e < E; e += 6) half[1][(size_t) e] = 0;
    const Dev<unsigned long long> d0(half[0]), d1(half[1]);
    const Dev<float> parts((size_t) n * kEmbd);
    ck(cudaMemset(parts.p, 0x5a, (size_t) n * kEmbd * 4), "memset");
    r.go(dx.p, di.p, rows, d0.p, E, parts.p);
    const auto first = parts.host((size_t) n * kEmbd);
    ok = true;
    for (int i = 0; i < n; ++i) {
        const float* row = first.data() + (size_t) i * kEmbd;
        if (half[0][(size_t) E + ids[(size_t) i]]) ok = ok && std::memcmp(row, y.data() + (size_t) i * kEmbd, kEmbd * 4) == 0;
        else
            for (int c = 0; c < kEmbd * 4; ++c) ok = ok && reinterpret_cast<const uint8_t*>(row)[c] == 0x5a;
    }
    mx::experts({kEmbd, kFF, kCap}, d1.p, E, n, r.scratch.p, r.pair.p, r.tok.p, r.lat.p, r.hidden.p, parts.p, stream);
    check(ok && std::memcmp(parts.host((size_t) n * kEmbd).data(), y.data(), (size_t) n * kEmbd * 4) == 0,
          s + "in two runs of half the experts: the same bits, the others' rows untouched");
}

// The longest chunk's rows have the bits of its quarters read alone.
void longest() {
    constexpr int kRows = 16384, kPart = kRows / 4, E = 512;
    const Dev<uint8_t> d(arranged(make_blobs(8)));
    const Dev<unsigned long long> dt(halves(E, [&](int e) { return d.p + (size_t) (e % 8) * L.bytes; }));
    const Dev<int32_t> di(choices(kRows, E, 15));
    const Dev<float> dx(normals((size_t) kRows * kEmbd, 16)), whole((size_t) kRows * kK * kEmbd), part((size_t) kPart * kK * kEmbd);
    Run(kRows, E).go(dx.p, di.p, kRows, dt.p, E, whole.p);
    ck(cudaStreamSynchronize(stream), "sync");
    const auto y = whole.host((size_t) kRows * kK * kEmbd);
    Run r(kPart, E);
    bool ok = true;
    for (int at = 0; at < kRows; at += kPart) {
        r.go(dx.p + (size_t) at * kEmbd, di.p + (size_t) at * kK, kPart, dt.p, E, part.p);
        const auto z = part.host((size_t) kPart * kK * kEmbd);
        ok = ok && std::memcmp(z.data(), y.data() + (size_t) at * kK * kEmbd, z.size() * 4) == 0;
    }
    check(ok, "16384 rows over 512 experts: the bits of four runs of 4096");
}

void widen() {
    constexpr int kRowsN = 24, kCols = 256;
    std::vector<uint8_t> b((size_t) kRowsN * kCols / 128 * 132);
    std::vector<double> want((size_t) kRowsN * kCols);
    std::mt19937 rng(12);
    for (size_t g = 0; g < b.size() / 132; ++g)
        for (int i = 0; i < 128; ++i) {
            uint8_t* p = b.data() + g * 132;
            if (i % 32 == 0) p[i / 32] = (uint8_t) (g == 0 && i == 0 ? 0xff : 20 + rng() % 210);
            uint8_t q = (uint8_t) (g < 4 ? g % 2 * 128 + i : rng());
            if ((q & 0x7f) == 0x7f) q = 0x7e;   // the format's NaN
            p[4 + i] = q;
            const int e = q >> 3 & 15, m = q & 7, s = p[i / 32];
            const double v = std::ldexp(e ? 1.0 + m / 8.0 : m / 8.0, (e ? e : 1) - 7) * (s == 0xff ? 0.0 : std::ldexp(1.0, s - 127));
            want[g * 128 + i] = q & 0x80 ? -v : v;
        }
    const Dev<uint8_t> db(b);
    const Dev<uint16_t> out(want.size());
    bk::mxfp8_bf16(db.p, kRowsN, kCols, out.p, stream);
    const auto h = out.host(want.size());
    bool ok = true;
    for (size_t i = 0; i < want.size(); ++i) {
        const uint32_t u = (uint32_t) h[i] << 16;
        float f;
        std::memcpy(&f, &u, 4);
        ok = ok && (double) f == want[i];
    }
    check(ok, "mxfp8_bf16: every value exact");
}

double median_us(const std::function<void()>& call, int reps = 9) {
    std::vector<double> t;
    cudaEvent_t a, b;
    cudaEventCreate(&a), cudaEventCreate(&b);
    for (int i = 0; i < reps + 2; ++i) {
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

void bench() {
    constexpr int E = 512;
    std::printf("bench (GPU time a call, warm; 512 experts of %zu bytes)\n", L.bytes);
    const Dev<uint8_t> d(L.bytes * E);
    const auto h = arranged(make_blobs(8));
    for (int e = 0; e < E; ++e) ck(cudaMemcpy(d.p + (size_t) e * L.bytes, h.data() + (size_t) (e % 8) * L.bytes, L.bytes, cudaMemcpyHostToDevice), "blob");
    const auto tab = halves(E, [&](int e) { return d.p + (size_t) e * L.bytes; });
    const Dev<unsigned long long> dt(tab);
    for (int rows : {512, 2048, 4096, 8192, 16384}) {
        const int64_t n = (int64_t) rows * kK;
        const Dev<int32_t> di(choices(rows, E, 5));
        const Dev<float> dx(normals((size_t) rows * kEmbd, 6)), out((size_t) n * kEmbd);
        Run r(rows, E);
        r.go(dx.p, di.p, rows, dt.p, E, out.p);
        const double tq = median_us([&] { mx::quantize_act(dx.p, rows, kEmbd, r.lat.p, stream); });
        const double tg = median_us([&] { mx::group(di.p, n, kK, E, r.scratch.p, r.pair.p, r.tok.p, stream); });
        const double te = median_us([&] {
            mx::experts({kEmbd, kFF, kCap}, dt.p, E, n, r.scratch.p, r.pair.p, r.tok.p, r.lat.p, r.hidden.p, out.p, stream);
        });
        std::printf("  %5d rows: round %6.1f us  group %6.1f us  experts %8.1f us  (%.0f T int8 ops/s)\n", rows, tq, tg, te,
                    (double) n * kEmbd * kFF * 4 / te * 1e-6);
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
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    try {
        widen();
        longest();
        parity(3, 40, 6);
        parity(700, 512, 6);
        parity(4096, 512, 6);
        if (timed) bench();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mx_prompt_parity: %s\n", e.what());
        return 1;
    }
    std::printf("mx_prompt_parity: %d failures\n", failures);
    return failures != 0;
}
