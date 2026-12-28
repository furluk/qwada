// tests/vision/cuda_parity.cu - the encoder's kernels against host references, a microbench line for each, and the
// whole CUDA encoder against the CPU encoder on an image.
//
//   vision_cuda_parity kernels
//   vision_cuda_parity encoder <mmproj.gguf> <image>
//
// kernels: random inputs at the real geometry (1152 columns, 16 heads of 72); each result against a double
// precision host computation of the same operation, bitwise repeatability, and a row's independence of the rows
// around it; then a timing line per kernel.  encoder: per tap relative L2 against the CPU encoder run with the same
// bf16 input rounding, and the end-to-end time.  Exit status 1 when a gate fails.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "qwada/vision/encoder_cpu.hpp"
#include "qwada/vision/encoder_cuda.hpp"
#include "products.hpp"
#include "vision_kernels.cuh"

using namespace qwada::vision;

namespace {

constexpr int E = 1152, H = 16, D = 72;
int g_fail = 0;
std::mt19937 rng(7);

#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

template <class T>
T* dev(const std::vector<T>& h) {
    T* d;
    CHECK(cudaMalloc(&d, h.size() * sizeof(T)));
    CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T>
T* dev_empty(size_t n) {
    T* d;
    CHECK(cudaMalloc(&d, n * sizeof(T)));
    CHECK(cudaMemset(d, 0, n * sizeof(T)));
    return d;
}
template <class T>
std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

std::vector<float> randn(size_t n, float sd) {
    std::normal_distribution<float> nd(0.f, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}

double rel_l2(const std::vector<double>& a, const std::vector<double>& ref) {
    double d = 0, r = 0;
    for (size_t i = 0; i < a.size(); ++i) { d += (a[i] - ref[i]) * (a[i] - ref[i]); r += ref[i] * ref[i]; }
    return std::sqrt(d / std::max(r, 1e-300));
}

void verdict(const char* what, double err, double gate) {
    const bool ok = err <= gate;
    std::printf("  %-34s rel L2 %.3e (gate %.0e)%s\n", what, err, gate, ok ? "" : "  FAIL");
    if (!ok) ++g_fail;
}

// ms per call of fn over `iters` after a warm-up
template <class F>
double time_ms(F fn, int iters = 20) {
    fn();
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) fn();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms;
    cudaEventElapsedTime(&ms, a, b);
    return ms / iters;
}

__half to_half(float f) { return __float2half_rn(f); }

// pictures that go through the layers together attend to themselves only, with the bits each has alone
void test_attention_pictures() {
    const int n = 200, pictures = 3, N = n * pictures;
    const float scale_log2 = (1.0f / std::sqrt((float) D)) * 1.4426950408889634f;
    const std::vector<float> r = randn(3 * (size_t) H * N * D, 1.5f);
    std::vector<__half> all[3], one[3];
    for (int m = 0; m < 3; ++m) {
        all[m].resize((size_t) H * N * D);
        for (size_t i = 0; i < all[m].size(); ++i) all[m][i] = to_half(r[(size_t) m * all[m].size() + i]);
    }
    __half *dq = dev(all[0]), *dk = dev(all[1]), *dv = dev(all[2]);
    __nv_bfloat16* dout = dev_empty<__nv_bfloat16>((size_t) N * E);
    launch_attention(dq, dk, dv, dout, n, pictures, scale_log2, 0);
    CHECK(cudaDeviceSynchronize());
    const auto together = host(dout, (size_t) N * E);
    bool same = true;
    for (int i = 0; i < pictures; ++i) {
        for (int m = 0; m < 3; ++m) {
            one[m].clear();
            for (int h = 0; h < H; ++h) {
                const auto from = all[m].begin() + (ptrdiff_t) (((size_t) h * N + (size_t) i * n) * D);
                one[m].insert(one[m].end(), from, from + n * D);
            }
        }
        __half *q1 = dev(one[0]), *k1 = dev(one[1]), *v1 = dev(one[2]);
        launch_attention(q1, k1, v1, dout, n, 1, scale_log2, 0);
        CHECK(cudaDeviceSynchronize());
        same = same && std::memcmp(together.data() + (size_t) i * n * E, host(dout, (size_t) n * E).data(), (size_t) n * E * 2) == 0;
        cudaFree(q1); cudaFree(k1); cudaFree(v1);
    }
    std::printf("  %d pictures together equal each alone: %s\n", pictures, same ? "yes" : "NO");
    if (!same) ++g_fail;
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
}

void test_attention() {
    std::printf("attention (fp16 q,k,v, 16 heads x 72, full, bf16 out)\n");
    const float scale_log2 = (1.0f / std::sqrt((float) D)) * 1.4426950408889634f;
    for (int n : {1, 5, 64, 100, 1000, 4096}) {
        std::vector<__half> q((size_t) H * n * D, to_half(0)), k = q, v = q;
        std::vector<double> qd((size_t) H * n * D), kd = qd, vd = qd;
        const std::vector<float> r = randn(3 * (size_t) H * n * D, 1.5f);
        for (int h = 0; h < H; ++h)
            for (int t = 0; t < n; ++t)
                for (int d = 0; d < D; ++d) {
                    const size_t s = ((size_t) h * n + t) * D + d, p = ((size_t) h * n + t) * D + d;
                    q[p] = to_half(r[s]); k[p] = to_half(r[(size_t) H * n * D + s]); v[p] = to_half(r[2 * (size_t) H * n * D + s]);
                    qd[s] = __half2float(q[p]); kd[s] = __half2float(k[p]); vd[s] = __half2float(v[p]);
                }
        __half *dq = dev(q), *dk = dev(k), *dv = dev(v);
        __nv_bfloat16* dout = dev_empty<__nv_bfloat16>((size_t) n * E);
        launch_attention(dq, dk, dv, dout, n, 1, scale_log2, 0);
        CHECK(cudaDeviceSynchronize());
        const auto o1 = host(dout, (size_t) n * E);
        launch_attention(dq, dk, dv, dout, n, 1, scale_log2, 0);
        CHECK(cudaDeviceSynchronize());
        const bool same = std::memcmp(o1.data(), host(dout, (size_t) n * E).data(), o1.size() * 2) == 0;
        // host reference on a sample of rows (all rows up to 64, else 64 spread rows)
        std::vector<double> got, ref;
        const int rows = std::min(n, 64);
        for (int ri = 0; ri < rows; ++ri) {
            const int t = n <= 64 ? ri : (int) ((int64_t) ri * (n - 1) / (rows - 1));
            for (int h = 0; h < H; ++h) {
                std::vector<double> sc(n);
                double mx = -1e300;
                for (int u = 0; u < n; ++u) {
                    double s = 0;
                    for (int d = 0; d < D; ++d) s += qd[((size_t) h * n + t) * D + d] * kd[((size_t) h * n + u) * D + d];
                    sc[u] = s / std::sqrt((double) D);
                    mx = std::max(mx, sc[u]);
                }
                double sum = 0;
                for (int u = 0; u < n; ++u) { sc[u] = std::exp(sc[u] - mx); sum += sc[u]; }
                for (int d = 0; d < D; ++d) {
                    double a = 0;
                    for (int u = 0; u < n; ++u) a += sc[u] * vd[((size_t) h * n + u) * D + d];
                    ref.push_back(a / sum);
                    got.push_back(__bfloat162float(o1[(size_t) t * E + h * D + d]));
                }
            }
        }
        char name[64];
        std::snprintf(name, sizeof name, "n=%d%s", n, same ? "" : " (not repeatable)");
        verdict(name, rel_l2(got, ref), 4e-3);
        if (!same) ++g_fail;
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
    }
    for (int n : {1024, 4096, 16384}) {
        std::vector<__half> z((size_t) H * n * D, to_half(0.5f));
        __half *dq = dev(z), *dk = dev(z), *dv = dev(z);
        __nv_bfloat16* dout = dev_empty<__nv_bfloat16>((size_t) n * E);
        const double ms = time_ms([&] { launch_attention(dq, dk, dv, dout, n, 1, scale_log2, 0); }, 5);
        const double flops = 4.0 * n * (double) n * D * H;
        std::printf("  bench attention n=%-6d %9.1f us/call  %6.1f TFLOP/s (16 heads x 72)\n", n, ms * 1e3, flops / (ms * 1e-3) / 1e12);
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
    }
}

void test_layernorm() {
    std::printf("layernorm (fp32 rows of 1152 -> bf16)\n");
    const int n = 37;
    std::vector<float> x = randn((size_t) n * E, 3.f), w = randn(E, 1.f), b = randn(E, 0.5f);
    for (auto& v : w) v += 1.f;
    float *dx = dev(x), *dw = dev(w), *db = dev(b);
    __nv_bfloat16* dy = dev_empty<__nv_bfloat16>((size_t) n * E);
    launch_layernorm(dx, dw, db, dy, n, 1e-6f, 0);
    CHECK(cudaDeviceSynchronize());
    const auto y = host(dy, (size_t) n * E);
    std::vector<double> got, ref;
    for (int t = 0; t < n; ++t) {
        double m = 0, q = 0;
        for (int c = 0; c < E; ++c) m += x[(size_t) t * E + c];
        m /= E;
        for (int c = 0; c < E; ++c) q += (x[(size_t) t * E + c] - m) * (x[(size_t) t * E + c] - m);
        const double inv = 1.0 / std::sqrt(q / E + 1e-6);
        for (int c = 0; c < E; ++c) {
            ref.push_back((x[(size_t) t * E + c] - m) * inv * w[c] + b[c]);
            got.push_back(__bfloat162float(y[(size_t) t * E + c]));
        }
    }
    verdict("37 rows", rel_l2(got, ref), 4e-3);
    // a row alone gives the same bits as inside the batch
    __nv_bfloat16* d1 = dev_empty<__nv_bfloat16>(E);
    launch_layernorm(dx + (size_t) 20 * E, dw, db, d1, 1, 1e-6f, 0);
    CHECK(cudaDeviceSynchronize());
    const bool same = std::memcmp(host(d1, E).data(), &y[(size_t) 20 * E], E * 2) == 0;
    std::printf("  row 20 alone equals row 20 in the batch: %s\n", same ? "yes" : "NO");
    if (!same) ++g_fail;
    const int big = 16384;
    std::vector<float> xb((size_t) big * E, 1.f);
    float* dxb = dev(xb);
    __nv_bfloat16* dyb = dev_empty<__nv_bfloat16>((size_t) big * E);
    const double ms = time_ms([&] { launch_layernorm(dxb, dw, db, dyb, big, 1e-6f, 0); });
    const double gb = (double) big * E * (4 + 2) / 1e9;
    std::printf("  bench layernorm n=%d %9.1f us/call  %6.0f GB/s\n", big, ms * 1e3, gb / (ms * 1e-3));
    cudaFree(dxb); cudaFree(dyb); cudaFree(d1); cudaFree(dy); cudaFree(dx); cudaFree(dw); cudaFree(db);
}

void test_embed_rope() {
    std::printf("embed finish, rope table\n");
    for (auto grid : {std::pair<int, int>{8, 6}, {48, 48}, {30, 40}}) {
        const int gx = grid.first, gy = grid.second, n = gx * gy;
        std::vector<float> pos = randn(48 * 48 * (size_t) E, 1.f), bias = randn(E, 1.f), x0 = randn((size_t) n * E, 1.f);
        float *dp = dev(pos), *db = dev(bias), *dx = dev(x0);
        launch_embed_finish(dx, db, dp, n, gx, gy, 0);
        float* tab = dev_empty<float>((size_t) n * 72);
        launch_rope_table(tab, n, gx, 0);
        CHECK(cudaDeviceSynchronize());
        const auto x = host(dx, (size_t) n * E);
        const auto tb = host(tab, (size_t) n * 72);
        std::vector<double> got, ref, gt, rt;
        auto taps = [&](int out_n, int i, int& i0, int& i1, double& d) {
            float sf = (float) out_n / 48;
            if (out_n > 1) sf = (float) (out_n - 1) / 47;
            const float v = (float) i / sf;
            int a = (int) std::floor(v), b2 = a + 1;
            a = std::max(0, std::min(a, 47)); b2 = std::max(0, std::min(b2, 47));
            d = std::max(0.0f, std::min(v - (float) a, 1.0f));
            i0 = a; i1 = b2;
        };
        for (int t = 0; t < n; t += std::max(1, n / 50)) {
            const int g = t / 4, r = t % 4, per = gx / 2;
            const int py = (g / per) * 2 + r / 2, px = (g % per) * 2 + r % 2;
            int xa, xb, ya, yb;
            double dx_, dy_;
            taps(gx, px, xa, xb, dx_);
            taps(gy, py, ya, yb, dy_);
            for (int c = 0; c < E; ++c) {
                const double pe = pos[((size_t) ya * 48 + xa) * E + c] * (1 - dx_) * (1 - dy_) + pos[((size_t) ya * 48 + xb) * E + c] * dx_ * (1 - dy_) +
                                  pos[((size_t) yb * 48 + xa) * E + c] * (1 - dx_) * dy_ + pos[((size_t) yb * 48 + xb) * E + c] * dx_ * dy_;
                ref.push_back(x0[(size_t) t * E + c] + bias[c] + pe);
                got.push_back(x[(size_t) t * E + c]);
            }
            float th = (float) py;
            for (int j = 0; j < 36; ++j) {
                if (j == 18) th = (float) px;
                rt.push_back(std::cos((double) th)); rt.push_back(std::sin((double) th));
                gt.push_back(tb[((size_t) t * 36 + j) * 2]); gt.push_back(tb[((size_t) t * 36 + j) * 2 + 1]);
                th *= std::pow(10000.0f, -2.0f / 36);
            }
        }
        char name[64];
        std::snprintf(name, sizeof name, "embed %dx%d", gx, gy);
        verdict(name, rel_l2(got, ref), 1e-6);
        std::snprintf(name, sizeof name, "rope table %dx%d", gx, gy);
        verdict(name, rel_l2(gt, rt), 1e-6);
        cudaFree(dp); cudaFree(db); cudaFree(dx); cudaFree(tab);
    }
}

void test_patches() {
    const int gx = 38, gy = 22, n = gx * gy;
    Image canvas{gx * 16, gy * 16, std::vector<uint8_t>((size_t) n * 768)};
    for (auto& v : canvas.rgb) v = (uint8_t) rng();
    std::vector<float> planar, ref;
    normalize_planar(canvas, planar);
    patchify(planar, {canvas.w, canvas.h}, Geometry{}, ref);
    uint8_t* rgb = dev(canvas.rgb);
    float* out = dev_empty<float>(ref.size());
    launch_patches(rgb, out, n, gx, 0);
    CHECK(cudaDeviceSynchronize());
    const bool same = std::memcmp(host(out, ref.size()).data(), ref.data(), ref.size() * 4) == 0;
    std::printf("patches equal the host's normalize_planar + patchify: %s\n", same ? "yes" : "NO");
    if (!same) ++g_fail;
    const double ms = time_ms([&] { launch_patches(rgb, out, n, gx, 0); });
    std::printf("  bench patches n=%d %9.1f us/call\n", n, ms * 1e3);
    cudaFree(rgb); cudaFree(out);
}

double gelu(double v) { return 0.5 * v * (1.0 + std::tanh(0.7978845608028654 * v * (1.0 + 0.044715 * v * v))); }

// Each product against a double precision reference on spread rows, and a row alone against the same row in the batch.
void test_products() {
    std::printf("products with bias and what follows (bf16 x bf16, fp32 sums)\n");
    constexpr int F = 4304, W = 4 * E, big = 12544;
    std::vector<__nv_bfloat16> hx((size_t) big * F), hw((size_t) W * W);
    {
        const std::vector<float> r = randn(1 << 20, 1.f);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2bfloat16(r[(i * 13 + i / 8191) & (r.size() - 1)]);
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = __float2bfloat16(r[(i * 7 + i / 4093 + 99) & (r.size() - 1)] * 0.05f);
    }
    const std::vector<float> hb = randn(W, 0.3f), hr = randn((size_t) big * 72, 1.f), hy = randn((size_t) 301 * E, 1.f);
    __nv_bfloat16 *x = dev(hx), *w = dev(hw), *y = dev_empty<__nv_bfloat16>((size_t) big * F);
    float *bias = dev(hb), *rope = dev(hr), *res = dev_empty<float>((size_t) big * E);
    __half* qkv = dev_empty<__half>((size_t) big * 3 * E);
    Products p;
    void* scratch = nullptr;
    CHECK(cudaMalloc(&scratch, Products::scratch_bytes(big) + 1));
    if (cublasCreate(&p.blas) != CUBLAS_STATUS_SUCCESS) std::exit(2);
    p.scratch = (float*) scratch;
    const auto must = [](bool ok) { if (!ok) { std::printf("  a product did not launch  FAIL\n"); std::exit(2); } CHECK(cudaDeviceSynchronize()); };
    const auto dot = [&](int r, int c, int k) {
        double d = hb[c];
        for (int i = 0; i < k; ++i) d += (double) __bfloat162float(hx[(size_t) r * k + i]) * __bfloat162float(hw[(size_t) c * k + i]);
        return d;
    };
    const auto check = [&](const char* what, const auto* out, int n, int cols, int k, double gate, const auto& want) {
        const auto o = host(out, (size_t) n * cols);
        std::vector<double> got, ref;
        for (int r = 0; r < n; r += 60)
            for (int c = 0; c < cols; ++c) { got.push_back((double) (float) o[(size_t) r * cols + c]); ref.push_back(want(r, c, dot(r, c, k))); }
        verdict(what, rel_l2(got, ref), gate);
    };
    const int n = 301, one = 137;
    must(p.gelu(x, w, bias, y, n, F, E));
    check("up 1152 -> 4304 + gelu", y, n, F, E, 4e-3, [](int, int, double d) { return gelu(d); });
    const auto all = host(y, (size_t) n * F);
    must(p.gelu(x + (size_t) one * E, w, bias, y, 1, F, E));
    const bool same = std::memcmp(host(y, F).data(), &all[(size_t) one * F], F * 2) == 0;
    std::printf("  a row alone equals the row in the batch: %s\n", same ? "yes" : "no");
    CHECK(cudaMemcpy(res, hy.data(), hy.size() * 4, cudaMemcpyHostToDevice));
    must(p.residual(x, w, bias, res, n, E, F));
    check("down 4304 -> 1152 + residual", res, n, E, F, 1e-5, [&](int r, int c, double d) { return d + hy[(size_t) r * E + c]; });
    CHECK(cudaMemcpy(res, hy.data(), hy.size() * 4, cudaMemcpyHostToDevice));
    must(p.residual(x, w, bias, res, n, E, E));
    check("out 1152 -> 1152 + residual", res, n, E, E, 1e-5, [&](int r, int c, double d) { return d + hy[(size_t) r * E + c]; });
    must(p.plain(x, w, bias, res, n, 2560, W));
    check("merger 4608 -> 2560", res, n, 2560, W, 1e-5, [](int, int, double d) { return d; });
    // q, k, v: tokens [40, 40 + n) of 400
    const int total = 400, first = 40;
    const size_t part = (size_t) total * E;
    CHECK(cudaMemset(qkv, 0, 3 * part * 2));
    must(p.qkv(x, w, bias, rope, qkv, qkv + part, qkv + 2 * part, total, first, n));
    const auto o = host(qkv, 3 * part);
    std::vector<double> got, ref;
    for (int r = 0; r < n; r += 60) {
        std::vector<double> d(3 * E);
        for (int c = 0; c < 3 * E; ++c) d[qkv_column(c)] = dot(r, c, E);
        for (int c = 0; c < 3 * E; ++c) {
            const int j = c % 36, a = c - c % D + j;
            const double cs = hr[((size_t) (first + r) * 36 + j) * 2], sn = hr[((size_t) (first + r) * 36 + j) * 2 + 1];
            ref.push_back(c >= 2 * E ? d[c] : c % D < 36 ? d[a] * cs - d[a + 36] * sn : d[a] * sn + d[a + 36] * cs);
            got.push_back(__half2float(o[c / E * part + ((size_t) (c % E / D) * total + first + r) * D + c % D]));
        }
    }
    verdict("q, k, v with the rotation", rel_l2(got, ref), 1e-3);
    bool outside = false;
    for (int h = 0; h < 3 * H; ++h)
        for (int t = 0; t < total; ++t)
            if (t < first || t >= first + n)
                for (int c = 0; c < D; ++c) outside |= __half2float(o[((size_t) h * total + t) * D + c]) != 0.f;
    if (outside) { std::printf("  wrote outside the group's tokens  FAIL\n"); ++g_fail; }
    for (int m : {1200, 4096, big}) {
        const double up = time_ms([&] { p.gelu(x, w, bias, y, m, F, E); }), down = time_ms([&] { p.residual(x, w, bias, res, m, E, F); }),
                     out = time_ms([&] { p.residual(x, w, bias, res, m, E, E); }),
                     in = time_ms([&] { p.qkv(x, w, bias, rope, qkv, qkv + (size_t) m * E, qkv + (size_t) 2 * m * E, m, 0, m); });
        std::printf("  bench products n=%-6d up %7.1f  down %7.1f  out %6.1f  qkv %6.1f us\n", m, up * 1e3, down * 1e3, out * 1e3, in * 1e3);
    }
    cublasDestroy(p.blas);
    for (void* q : {(void*) x, (void*) w, (void*) y, (void*) bias, (void*) rope, (void*) res, (void*) qkv, scratch}) cudaFree(q);
}

// three pairs of different frames, together in one pass, against the CPU encoder pair by pair
void run_frame_pairs(const Image& img, CpuEncoder& cpu, CudaEncoder& gpu) {
    const Size sz{320, 192};
    const size_t bytes = (size_t) sz.w * sz.h * 3;
    const Image base = to_canvas(img, sz);
    Image clip{sz.w, sz.h, {}, 3};
    std::vector<double> ref;
    std::vector<float> first;
    for (int f = 0; f < 6; ++f) {
        Image frame = base;
        std::rotate(frame.rgb.begin(), frame.rgb.begin() + f * 3 * 40, frame.rgb.end());
        for (uint8_t& v : frame.rgb) v = (uint8_t) (v / (1 + f % 3));
        clip.rgb.insert(clip.rgb.end(), frame.rgb.begin(), frame.rgb.end());
        std::vector<float> planar, patches, rows;
        normalize_planar(frame, planar);
        patchify(planar, sz, Geometry{}, patches);
        if (f % 2 == 0) { first = patches; continue; }
        if (!cpu.encode(first, sz, rows, {}, &patches)) { ++g_fail; return; }
        ref.insert(ref.end(), rows.begin(), rows.end());
    }
    std::vector<float> all, one;
    if (!gpu.encode(clip, all)) { std::printf("encode: %s\n", gpu.last_error().c_str()); ++g_fail; return; }
    verdict("three frame pairs vs CPU", rel_l2(std::vector<double>(all.begin(), all.end()), ref), 1e-1);
    std::vector<double> alone;
    for (int p = 0; p < 3; ++p) {
        const auto from = clip.rgb.begin() + (ptrdiff_t) ((size_t) p * 2 * bytes);
        if (!gpu.encode({sz.w, sz.h, {from, from + (ptrdiff_t) (2 * bytes)}, 1}, one)) { ++g_fail; return; }
        alone.insert(alone.end(), one.begin(), one.end());
    }
    verdict("three frame pairs vs each alone", rel_l2(std::vector<double>(all.begin(), all.end()), alone), 1e-1);
}

int run_encoder(const char* mmproj, const char* image) {
    std::string err;
    Mmproj mp;
    if (!mp.open(qwada::core::FileRange(mmproj), err)) { std::printf("%s\n", err.c_str()); return 2; }
    std::ifstream f(image, std::ios::binary);
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    Image img;
    if (!decode_image(bytes.data(), bytes.size(), img, err)) { std::printf("%s\n", err.c_str()); return 2; }
    const Geometry geo;
    const Size sz = fit_size(img.w, img.h, geo);
    std::vector<float> planar, patches;
    const Image canvas = to_canvas(img, sz);
    normalize_planar(canvas, planar);
    patchify(planar, sz, geo, patches);
    const int tokens = sz.w / 32 * (sz.h / 32);
    std::printf("encoder: %dx%d -> %d tokens\n", img.w, img.h, tokens);
    CpuEncoder cpu;
    if (!cpu.init(mp, 4, true, false, err)) { std::printf("%s\n", err.c_str()); return 2; }
    std::vector<std::pair<std::string, std::vector<float>>> ref;
    std::vector<float> ref_out;
    if (!cpu.encode(patches, sz, ref_out, [&](const std::string& n, const float* d, size_t c) { ref.push_back({n, std::vector<float>(d, d + c)}); })) return 2;
    CudaEncoder gpu;
    if (!gpu.init(mp, std::max(tokens, 180), err)) { std::printf("cuda init: %s\n", err.c_str()); return 2; }
    std::printf("  device memory: %.0f MiB\n", gpu.device_bytes() / 1048576.0);
    std::vector<float> out;
    size_t k = 0;
    auto tap = [&](const std::string& n, const float* d, size_t c) {
        if (k < ref.size() && ref[k].first == n && ref[k].second.size() == c) {
            std::vector<double> a(d, d + c), r(ref[k].second.begin(), ref[k].second.end());
            // after the first layers a bf16 rounding flip spreads; on a photo the reference's own runs differ by 1e-1 at the output
            const double gate = n == "embed" ? 1e-6 : (n == "post_ln" || n == "out") ? 1e-1 : 3e-2;
            char name[64];
            std::snprintf(name, sizeof name, "%s", n.c_str());
            if (n == "embed" || n.rfind("layer_out.", 0) == 0 && (n == "layer_out.0" || n == "layer_out.13" || n == "layer_out.26") || n == "post_ln" || n == "out")
                verdict(name, rel_l2(a, r), gate);
            else if (rel_l2(a, r) > gate) { verdict(name, rel_l2(a, r), gate); }
            ++k;
        } else {
            // the CPU taps include layer-0 FFN taps and the like that the GPU does not emit; skip to the match
            while (k < ref.size() && ref[k].first != n) ++k;
            if (k < ref.size()) { std::vector<double> a(d, d + c), r(ref[k].second.begin(), ref[k].second.end()); verdict(n.c_str(), rel_l2(a, r), 3e-2); ++k; }
        }
    };
    if (!gpu.encode(canvas, out, tap)) { std::printf("encode: %s\n", gpu.last_error().c_str()); return 2; }
    std::vector<double> a(out.begin(), out.end()), r(ref_out.begin(), ref_out.end());
    verdict("final embeddings vs CPU", rel_l2(a, r), 1e-1);
    const int width = (int) (out.size() / tokens);
    double mn = 1;
    for (int t = 0; t < tokens; ++t) {
        double d = 0, na = 0, nb = 0;
        for (int c = 0; c < width; ++c) { d += (double) out[(size_t) t * width + c] * ref_out[(size_t) t * width + c]; na += (double) out[(size_t) t * width + c] * out[(size_t) t * width + c]; nb += (double) ref_out[(size_t) t * width + c] * ref_out[(size_t) t * width + c]; }
        mn = std::min(mn, d / std::sqrt(na * nb));
    }
    std::printf("  min row cosine %.5f\n", mn);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 5; ++i) gpu.encode(canvas, out);
    std::printf("  encode (warm) %.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 5);
    run_frame_pairs(img, cpu, gpu);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && !std::strcmp(argv[1], "kernels")) {
        test_layernorm();
        test_embed_rope();
        test_patches();
        test_products();
        test_attention();
        test_attention_pictures();
    } else if (argc >= 4 && !std::strcmp(argv[1], "encoder")) {
        run_encoder(argv[2], argv[3]);
    } else {
        std::fprintf(stderr, "usage: vision_cuda_parity kernels | encoder <mmproj.gguf> <image>\n");
        return 2;
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
