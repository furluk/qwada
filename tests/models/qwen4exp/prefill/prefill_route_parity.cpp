// prefill_route_parity - the prompt path's router and expert combine at each shape's routing (512 experts picking 10,
// 256 picking 8, and a count neither warp kernel is built for, which takes the generic top-k kernel): the router against
// a plain CPU rule (softmax over all experts, the top k with ties to the lower index, renormalized with the 2^-14 clamp),
// ids exact and weights to 1e-6; the combine (the shape's pick count unrolled, any other count in a loop) against a
// double-precision sum.  Then both timed at a prompt chunk.  Exit 77 without a CUDA device.
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace P = basalt::prefill;
namespace Q = basalt::models::qwen4exp;

namespace {

int g_fail = 0;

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
    for (int e = 0; e < 6; ++e) h[(size_t) 2 * ne + 30 + e] = h[(size_t) 2 * ne + 5];   // ties in row 2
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
    double err = 0;
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < N; ++d) {
            double s = 0;
            for (int j = 0; j < kt; ++j)
                s += (double) w[(size_t) t * kt + j] * Dm[(size_t) slot[(size_t) t * kt + j] * N + d];
            s += (double) shared[(size_t) t * N + d] / (1.0 + std::exp(-(double) sg[(size_t) t]));
            err = std::max(err, std::fabs(s - (double) bo[(size_t) t * N + d]) / (1.0 + std::fabs(s)));
        }
    const bool ok = err < 1e-5;
    std::printf("moe_combine hidden %d, %d picks (%s), %d tokens: rel err vs double %.2e%s\n", N, kt,
                kt == Q::active_shape().top_k ? "unrolled" : "loop", T, err, ok ? "" : "  FAIL");
    g_fail += !ok;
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

}  // namespace

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) return 77;
    std::mt19937 rng(23);
    for (int i = 0; i < Q::kShapeCount; ++i) {
        Q::active_shape_index_ref() = i;
        const Q::Shape& s = Q::active_shape();
        std::printf("-- hidden %d, %d experts picking %d\n", s.embd, s.n_expert, s.top_k);
        for (int T : {1, 37, 4096}) route_case(s.n_expert, s.top_k, T, rng);
        route_case(s.n_expert, s.top_k == 10 ? 8 : 10, 37, rng);   // the generic top-k kernel
        for (int T : {1, 37, 1024}) combine_case(s.top_k, T, rng);
        combine_case(s.top_k - 2, 37, rng);
    }
    std::printf("prefill_route_parity: %s\n", g_fail ? "FAIL" : "OK");
    return g_fail ? 1 : 0;
}
