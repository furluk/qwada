// prefill_route_parity - the prompt path's router and expert combine at each shape's routing (512 experts picking 10,
// 256 picking 8, and a count neither warp kernel is built for, which takes the generic top-k kernel): the router against
// a plain CPU rule (softmax over all experts, the top k with ties to the lower index, renormalized with the 2^-14 clamp),
// ids exact and weights to 1e-6; the combine (the shape's pick count unrolled, any other count in a loop) against a
// double-precision sum.  Check the fused residual write against separate launches and a CPU reference.
// --bench sweeps prompt sizes and compares repeated inputs with rotations larger than L2.  Exit 77 without CUDA.
#include "../../../exclusive_cuda.hpp"
#include "qwada/models/qwen4exp/prefill/kernels.hpp"
#include "qwada/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace P = qwada::prefill;
namespace Q = qwada::models::qwen4exp;

namespace {

int g_fail = 0;

// Gather FP32 activations into mapped memory, including repeated and out-of-order rows.
void check_cpu_download() {
    const int width = Q::active_shape().embd;
    constexpr int tokens = 1023, rows = 293;
    std::mt19937 rng(51);
    std::vector<uint32_t> bits((size_t) tokens * width);
    for (auto& x : bits) x = rng();
    uint16_t* x = nullptr;
    int32_t *ids = nullptr, *src = nullptr;
    uint32_t* out = nullptr;
    uint16_t* dst = nullptr;
    const size_t bytes = (size_t) width * sizeof(uint32_t);
    bool ok = cudaMalloc(&x, tokens * bytes) == cudaSuccess &&
              cudaMemcpy(x, bits.data(), tokens * bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaHostAlloc(&ids, rows * sizeof(int32_t), cudaHostAllocMapped) == cudaSuccess &&
              cudaHostAlloc(&out, rows * bytes, cudaHostAllocMapped) == cudaSuccess &&
              cudaHostGetDevicePointer((void**) &src, ids, 0) == cudaSuccess &&
              cudaHostGetDevicePointer((void**) &dst, out, 0) == cudaSuccess;
    if (ok) {
        for (int i = 0; i < rows; ++i) ids[i] = (int) (rng() % tokens);
        ids[0] = ids[rows - 1] = tokens - 1;
        ids[1] = 0;
        P::gather_rows16(x, src, dst, rows, width * 2, nullptr);
        ok = cudaDeviceSynchronize() == cudaSuccess;
        for (int i = 0; ok && i < rows; ++i)
            ok = std::memcmp(out + i * width, bits.data() + ids[i] * width, bytes) == 0;
    }
    if (out) cudaFreeHost(out);
    if (ids) cudaFreeHost(ids);
    if (x) cudaFree(x);
    std::printf("mapped CPU activation rows: %s\n", ok ? "bitwise match" : "FAIL");
    g_fail += !ok;
}

void cpu_route(const float* logits, int ne, int kt, int* ids, double* w) {
    double m = -INFINITY;
    for (int e = 0; e < ne; ++e) m = std::max(m, (double) logits[e]);
    std::vector<double> p((size_t) ne);
    double sum = 0;
    for (int e = 0; e < ne; ++e) sum += p[(size_t) e] = std::exp((double) logits[e] - m);
    for (double& x : p) x /= sum;
    std::vector<int> order((size_t) ne);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return p[(size_t) a] > p[(size_t) b]; });
    double sel = 0;
    for (int i = 0; i < kt; ++i) sel += p[(size_t) order[(size_t) i]];
    sel = std::max(sel, 6.103515625e-5);
    for (int i = 0; i < kt; ++i) { ids[i] = order[(size_t) i]; w[i] = p[(size_t) order[(size_t) i]] / sel; }
}

void route_case(int ne, int kt, int T, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 2.f);
    std::vector<float> h((size_t) T * ne);
    for (float& x : h) x = nd(rng);
    const size_t tie_row = (size_t) std::min(2, T - 1) * ne;
    for (int e = 0; e < 6; ++e) h[tie_row + 30 + e] = h[tie_row + 5];
    float *dl = nullptr, *dw = nullptr;
    int32_t* di = nullptr;
    cudaMalloc((void**) &dl, h.size() * 4);
    cudaMalloc((void**) &dw, (size_t) T * kt * 4);
    cudaMalloc((void**) &di, (size_t) T * kt * 4);
    cudaMemcpy(dl, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    P::route(dl, di, dw, T, ne, kt, nullptr);
    std::vector<int32_t> ids((size_t) T * kt);
    std::vector<float> w((size_t) T * kt);
    cudaMemcpy(ids.data(), di, ids.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(w.data(), dw, w.size() * 4, cudaMemcpyDeviceToHost);
    int bad_ids = 0;
    double werr = 0;
    std::vector<int> rid((size_t) kt);
    std::vector<double> rw((size_t) kt);
    for (int t = 0; t < T; ++t) {
        cpu_route(h.data() + (size_t) t * ne, ne, kt, rid.data(), rw.data());
        for (int i = 0; i < kt; ++i) {
            bad_ids += ids[(size_t) t * kt + i] != rid[(size_t) i];
            werr = std::max(werr, std::fabs((double) w[(size_t) t * kt + i] - rw[(size_t) i]));
        }
    }
    const bool ok = bad_ids == 0 && werr < 1e-6;
    std::printf("route %d x %d, %d tokens: ids vs CPU %d differ, weights %.2e%s\n", ne, kt, T, bad_ids, werr, ok ? "" : "  FAIL");
    g_fail += !ok;
    if (T >= 4096) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int i = 0; i < 5; ++i) P::route(dl, di, dw, T, ne, kt, nullptr);
        cudaEventRecord(e0);
        for (int i = 0; i < 50; ++i) P::route(dl, di, dw, T, ne, kt, nullptr);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        std::printf("bench: route %d x %d, %d tokens: %.1f us\n", ne, kt, T, 1000.f * ms / 50);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
    cudaFree(dl); cudaFree(dw); cudaFree(di);
}

// The fused write must preserve every residual, inverse RMS and BF16 input to the next projection.
void check_write(int T, const float* dm, const int32_t* slot, const float* weights, const float* shared,
                 const float* sg, const float* bo, const std::vector<double>& combined) {
    constexpr int hc = 4;
    constexpr float eps = 1e-6f;
    const int N = Q::active_shape().embd, K = Q::active_shape().top_k, D = hc * N;
    std::mt19937 rng(37);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<float> initial(T * D), norm(D), inj(T * hc);
    for (auto& x : initial) x = u(rng);
    for (auto& x : norm) x = 1 + u(rng);
    for (auto& x : inj) x = u(rng);
    float *r, *g, *w, *rs;
    uint16_t* xn;
    cudaMalloc(&r, initial.size() * sizeof(float));
    cudaMalloc(&g, inj.size() * sizeof(float));
    cudaMalloc(&w, norm.size() * sizeof(float));
    cudaMalloc(&rs, inj.size() * sizeof(float));
    cudaMalloc(&xn, initial.size() * sizeof(uint16_t));
    cudaMemcpy(g, inj.data(), inj.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(w, norm.data(), norm.size() * sizeof(float), cudaMemcpyHostToDevice);
    std::vector<float> out[2], scales[2];
    std::vector<uint16_t> image[2];
    for (int pass = 0; pass < 3; ++pass) {
        const int f = pass != 0;
        cudaMemcpy(r, initial.data(), initial.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemset(rs, 0xff, inj.size() * sizeof(float));
        cudaMemset(xn, 0xff, initial.size() * sizeof(uint16_t));
        if (!f) P::gr_write_norm_rs(r, bo, g, hc, w, eps, rs, xn, T, nullptr);
        else {
            // Split the window and submit the last rows first to change their positions.
            const int width = pass == 1 ? T : 7;
            for (int end = T; end > 0; end -= width) {
                const int t = std::max(0, end - width);
                P::moe_combine_norm(dm, slot + t * K, weights + t * K, shared + t * N, sg + t, r + t * D, g + t * hc,
                                     w, eps, rs + t * hc, xn + t * D, end - t, nullptr);
            }
        }
        out[f].resize(T * D); scales[f].resize(T * hc); image[f].resize(T * D);
        if (cudaMemcpy(out[f].data(), r, T * D * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(scales[f].data(), rs, T * hc * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(image[f].data(), xn, T * D * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) std::abort();
        if (f && (std::memcmp(out[0].data(), out[1].data(), T * D * sizeof(float)) ||
                  std::memcmp(scales[0].data(), scales[1].data(), T * hc * sizeof(float)) || image[0] != image[1])) {
            std::printf("FAIL: combine+norm T %d pass %d differs from separate launches\n", T, pass);
            ++g_fail;
        }
    }
    uint64_t hash = 14695981039346656037ull;
    auto mix = [&](const auto& values) {
        const auto* bytes = reinterpret_cast<const unsigned char*>(values.data());
        for (size_t i = 0; i < values.size() * sizeof(values[0]); ++i) hash = (hash ^ bytes[i]) * 1099511628211ull;
    };
    mix(out[1]); mix(scales[1]); mix(image[1]);
    std::printf("combine+norm N %d T %d hash %016llx\n", N, T, (unsigned long long) hash);
    double abs = 0, rel = 0, bf_err = 0;
    for (int row = 0; row < T * hc; ++row) {
        const double gate = 2.0 / (1.0 + std::exp(-(double) inj[row] / hc));
        double sum = 0;
        for (int d = 0; d < N; ++d) {
            const int i = row * N + d;
            const double x = initial[i] + combined[(row / hc) * N + d] * gate;
            sum += x * x;
            const double err = std::fabs(out[1][i] - x);
            abs = std::max(abs, err);
            rel = std::max(rel, err / (1.0 + std::fabs(x)));
        }
        const double scale = 1.0 / std::sqrt(sum / N + eps);
        const double err = std::fabs(scales[1][row] - scale);
        abs = std::max(abs, err);
        rel = std::max(rel, err / scale);
        for (int d = 0; d < N; ++d) {
            const int i = row * N + d;
            const double x = initial[i] + combined[(row / hc) * N + d] * gate;
            const double ref = x * scale * norm[i % D];
            const uint32_t bits = (uint32_t) image[1][i] << 16;
            float got;
            std::memcpy(&got, &bits, sizeof(got));
            if (!std::isfinite(got) || !std::isfinite(out[1][i]) || !std::isfinite(scales[1][row])) ++g_fail;
            bf_err = std::max(bf_err, std::fabs(ref - got) / (1.0 + std::fabs(ref)));
        }
    }
    const bool ok = rel < 1e-5 && bf_err < 0.004;
    std::printf("combine+norm T %d CPU max abs/rel %.2e/%.2e BF16 rel %.2e%s\n", T, abs, rel, bf_err, ok ? "" : " FAIL");
    g_fail += !ok;
    cudaFree(r); cudaFree(g); cudaFree(w); cudaFree(rs); cudaFree(xn);
}

void combine_case(int kt, int T, std::mt19937& rng) {
    const int N = Q::active_shape().embd;
    const int rows = T * kt;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::vector<float> Dm((size_t) rows * N), w((size_t) rows), shared((size_t) T * N), sg((size_t) T);
    std::vector<int32_t> slot((size_t) rows);
    for (float& x : Dm) x = nd(rng);
    for (float& x : w) x = u(rng);
    for (float& x : shared) x = nd(rng);
    for (float& x : sg) x = nd(rng);
    std::iota(slot.begin(), slot.end(), 0);
    std::shuffle(slot.begin(), slot.end(), rng);
    float *dD = nullptr, *dw = nullptr, *dsh = nullptr, *dsg = nullptr, *dbo = nullptr;
    int32_t* dslot = nullptr;
    cudaMalloc((void**) &dD, Dm.size() * 4); cudaMalloc((void**) &dw, w.size() * 4);
    cudaMalloc((void**) &dsh, shared.size() * 4); cudaMalloc((void**) &dsg, sg.size() * 4);
    cudaMalloc((void**) &dbo, shared.size() * 4); cudaMalloc((void**) &dslot, slot.size() * 4);
    cudaMemcpy(dD, Dm.data(), Dm.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dsh, shared.data(), shared.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dsg, sg.data(), sg.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dslot, slot.data(), slot.size() * 4, cudaMemcpyHostToDevice);
    P::moe_combine(dD, dslot, dw, dsh, dsg, dbo, T, kt, nullptr);
    std::vector<float> bo(shared.size());
    cudaMemcpy(bo.data(), dbo, bo.size() * 4, cudaMemcpyDeviceToHost);
    std::vector<double> combined(bo.size());
    double err = 0;
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < N; ++d) {
            double s = 0;
            for (int j = 0; j < kt; ++j)
                s += (double) w[(size_t) t * kt + j] * Dm[(size_t) slot[(size_t) t * kt + j] * N + d];
            s += (double) shared[(size_t) t * N + d] / (1.0 + std::exp(-(double) sg[(size_t) t]));
            combined[t * N + d] = s;
            err = std::max(err, std::fabs(s - (double) bo[(size_t) t * N + d]) / (1.0 + std::fabs(s)));
        }
    const bool ok = err < 1e-5;
    std::printf("moe_combine hidden %d, %d picks (%s), %d tokens: rel err vs double %.2e%s\n", N, kt,
                kt == Q::active_shape().top_k ? "unrolled" : "loop", T, err, ok ? "" : "  FAIL");
    g_fail += !ok;
    if (kt == Q::active_shape().top_k) check_write(T, dD, dslot, dw, dsh, dsg, dbo, combined);
    if (T >= 1024) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int i = 0; i < 5; ++i) P::moe_combine(dD, dslot, dw, dsh, dsg, dbo, T, kt, nullptr);
        cudaEventRecord(e0);
        for (int i = 0; i < 50; ++i) P::moe_combine(dD, dslot, dw, dsh, dsg, dbo, T, kt, nullptr);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        std::printf("bench: moe_combine hidden %d, %d picks, %d tokens: %.1f us\n", N, kt, T, 1000.f * ms / 50);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
    cudaFree(dD); cudaFree(dw); cudaFree(dsh); cudaFree(dsg); cudaFree(dbo); cudaFree(dslot);
}

// Vary the live intermediate while keeping the expert rows shuffled.
void combine_bench(int T, size_t l2, std::mt19937& rng) {
    const int N = Q::active_shape().embd, K = Q::active_shape().top_k;
    const size_t n = (size_t) T * N;
    // Unique bulk buffers: picks, shared row, four residual streams and their BF16 image.
    const size_t bytes = (K + 1 + 4 + 2) * n * sizeof(float);
    const size_t sets = (3 * l2 + bytes - 1) / bytes;
    std::vector<int32_t> slot(T * K);
    std::iota(slot.begin(), slot.end(), 0);
    std::shuffle(slot.begin(), slot.end(), rng);
    auto alloc = [](size_t count) {
        float* p = nullptr;
        if (cudaMalloc(&p, count * sizeof(float)) != cudaSuccess) std::abort();
        cudaMemset(p, 0x3c, count * sizeof(float));
        return p;
    };
    float *dm = alloc(sets * n * K), *w = alloc(T * K), *shared = alloc(sets * n), *sg = alloc(T), *bo = alloc(n);
    float *r = alloc(sets * 4 * n), *inj = alloc(T * 4), *norm = alloc(4 * N), *rs = alloc(T * 4);
    auto* xn = reinterpret_cast<uint16_t*>(alloc(sets * 2 * n));
    auto* idx = reinterpret_cast<int32_t*>(alloc(T * K));
    cudaMemcpy(idx, slot.data(), slot.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    auto run = [&](int tile, int rep) {
        if (tile <= 0) {
            const size_t off = tile < 0 ? (rep % sets) * n : 0;
            P::moe_combine_norm(dm + off * K, idx, w, shared + off, sg, r + off * 4, inj, norm, 1e-6f,
                                rs, xn + off * 4, T, nullptr);
            return;
        }
        for (int t = 0; t < T; t += tile) {
            const int B = std::min(tile, T - t);
            P::moe_combine(dm, idx + t * K, w + t * K, shared + t * N, sg + t, bo, B, K, nullptr);
            P::gr_write_norm_rs(r + 4 * t * N, bo, inj + 4 * t, 4, norm, 1e-6f, rs + 4 * t, xn + 4 * t * N, B, nullptr);
        }
    };
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    const int reps = std::max(3, 32768 / T);
    const int tiles[] = {T, 512, 2048, 0, -1};
    const int modes = sets > 1 ? 5 : 4;
    double times[5][5] = {};
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < modes; ++j) {
            const int k = (i & 1) ? modes - 1 - j : j;
            run(tiles[k], 0);
            cudaEventRecord(a);
            for (int rep = 1; rep <= reps; ++rep) run(tiles[k], rep);
            cudaEventRecord(b);
            float ms = 0;
            if (cudaEventSynchronize(b) != cudaSuccess || cudaEventElapsedTime(&ms, a, b) != cudaSuccess) std::abort();
            times[k][i] = 1000.0 * ms / reps;
        }
    }
    for (auto& samples : times) std::sort(samples, samples + 5);
    std::printf("combine+norm N %d T %d bo %.1f MiB: split %.2f tile512 %.2f tile2048 %.2f fused %.2f us %.1f GB/s",
                N, T, n * 4. / (1 << 20), times[0][2], times[1][2], times[2][2], times[3][2],
                (bytes + 4 * n * sizeof(float)) / (1000 * times[3][2]));
    if (sets > 1) std::printf(" rotating %zu x %.1f MiB %.2f us", sets, bytes / 1048576.0, times[4][2]);
    std::printf("\n");
    cudaEventDestroy(a); cudaEventDestroy(b);
    for (float* p : {dm, w, shared, sg, bo, r, inj, norm, rs}) cudaFree(p);
    cudaFree(idx); cudaFree(xn);
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
        else if (std::strcmp(argv[i], "--exclusive-cuda") == 0) {
            if (!qwada::test::claim_cuda()) return 1;
        } else return 1;
    }
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) return 77;
    int l2 = 0;
    if (bench) {
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess ||
            l2 <= 0) return 1;
        std::printf("L2 %.1f MiB\n", l2 / 1048576.0);
    }
    std::mt19937 rng(23);
    for (int i = 0; i < Q::kShapeCount; ++i) {
        Q::active_shape_index_ref() = i;
        const Q::Shape& s = Q::active_shape();
        std::printf("-- hidden %d, %d experts picking %d\n", s.embd, s.n_expert, s.top_k);
        if (Q::shape_is_flash()) check_cpu_download();
        for (int T : {1, 37, 4096}) route_case(s.n_expert, s.top_k, T, rng);
        route_case(s.n_expert, s.top_k == 10 ? 8 : 10, 37, rng);   // the generic top-k kernel
        for (int T : {1, 37, 1024}) combine_case(s.top_k, T, rng);
        combine_case(s.top_k - 2, 37, rng);
        if (bench)
            for (int t : {256, 512, 1024, 2048, 4096, 8192, 16384, 32768}) combine_bench(t, l2, rng);
    }
    std::printf("prefill_route_parity: %s\n", g_fail ? "FAIL" : "OK");
    return g_fail ? 1 : 0;
}
