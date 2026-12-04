// tests/models/qwen4exp/kernels/native_router_parity.cpp - the fused router at each width it is built for (512 experts picking 10,
// 256 picking 8): the single and the multi-row call against a plain CPU reference (softmax over all experts, the top k
// with ties to the lower index, renormalized with the 2^-14 clamp) and against the generic top-k kernel; then both
// kernels timed.
//   native_router_parity [iters]
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/models/qwen4exp/kernels/router_top10.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
// one row: ids and renormalized weights
void cpu_route(const float* logits, int ne, int kt, std::vector<int>& ids, std::vector<double>& w) {
    double m = -INFINITY;
    for (int e = 0; e < ne; ++e) m = std::max(m, (double) logits[e]);
    std::vector<double> p((size_t) ne);
    double sum = 0;
    for (int e = 0; e < ne; ++e) sum += p[(size_t) e] = std::exp((double) logits[e] - m);
    for (double& x : p) x /= sum;
    std::vector<int> order((size_t) ne);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return p[(size_t) a] > p[(size_t) b]; });
    ids.assign(order.begin(), order.begin() + kt);
    double sel = 0;
    for (int i = 0; i < kt; ++i) sel += p[(size_t) ids[(size_t) i]];
    sel = std::max(sel, 6.103515625e-5);
    w.resize((size_t) kt);
    for (int i = 0; i < kt; ++i) w[(size_t) i] = p[(size_t) ids[(size_t) i]] / sel;
}
}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 2000;
    constexpr int T = 64;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 2.f);
    cudaStream_t st;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    int fail = 0;
    for (const auto [ne, kt] : {std::pair{512, 10}, std::pair{256, 8}}) {
        std::vector<float> h((size_t) T * ne);
        for (float& x : h) x = nd(rng);
        for (int e = 0; e < 8; ++e) h[(size_t) 3 * ne + 40 + e] = h[(size_t) 3 * ne + 7];   // ties in row 3
        float *dl = nullptr, *dw = nullptr, *dw1 = nullptr, *dwg = nullptr;
        int32_t *di = nullptr, *di1 = nullptr, *dig = nullptr;
        ck(cudaMalloc(&dl, h.size() * 4), "malloc");
        for (auto p : {&dw, &dw1, &dwg}) ck(cudaMalloc(p, (size_t) T * kt * 4), "malloc");
        for (auto p : {&di, &di1, &dig}) ck(cudaMalloc(p, (size_t) T * kt * 4), "malloc");
        ck(cudaMemcpy(dl, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "up");
        k::native_router_multi(dl, di, dw, T, ne, kt, st);
        for (int t = 0; t < T; ++t) k::native_router(dl + (size_t) t * ne, di1 + t * kt, dw1 + t * kt, ne, kt, st);
        k::router_top10(dl, T, ne, kt, dig, dwg, st);
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<int32_t> ids((size_t) T * kt), ids1(ids.size()), idsg(ids.size());
        std::vector<float> w(ids.size()), w1(ids.size()), wg(ids.size());
        ck(cudaMemcpy(ids.data(), di, ids.size() * 4, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(ids1.data(), di1, ids.size() * 4, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(idsg.data(), dig, ids.size() * 4, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(w.data(), dw, w.size() * 4, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(w1.data(), dw1, w.size() * 4, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(wg.data(), dwg, w.size() * 4, cudaMemcpyDeviceToHost), "down");
        int id_cpu = 0, id_gen = 0, single = 0;
        double werr = 0, gerr = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<int> rid;
            std::vector<double> rw;
            cpu_route(h.data() + (size_t) t * ne, ne, kt, rid, rw);
            for (int i = 0; i < kt; ++i) {
                const size_t j = (size_t) t * kt + i;
                id_cpu += ids[j] != rid[(size_t) i];
                id_gen += ids[j] != idsg[j];
                single += ids[j] != ids1[j] || std::memcmp(&w[j], &w1[j], 4) != 0;
                werr = std::max(werr, std::fabs((double) w[j] - rw[(size_t) i]));
                gerr = std::max(gerr, std::fabs((double) w[j] - (double) wg[j]));
            }
        }
        const bool ok = id_cpu == 0 && id_gen == 0 && single == 0 && werr < 1e-6 && gerr < 1e-6;
        std::printf("%d x %d: ids vs CPU %d, vs generic %d differ; single vs multi %d differ; weights vs CPU %.2e, vs generic "
                    "%.2e%s\n", ne, kt, id_cpu, id_gen, single, werr, gerr, ok ? "" : "  FAIL");
        fail += !ok;
        // microbench: one decode row and a verify window's 8 rows
        for (const int n : {1, 8}) {
            float ms[2];
            for (int v = 0; v < 2; ++v) {
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0); cudaEventCreate(&e1);
                for (int i = 0; i < 50; ++i) v == 0 ? k::native_router_multi(dl, di, dw, n, ne, kt, st) : k::router_top10(dl, n, ne, kt, dig, dwg, st);
                cudaEventRecord(e0, st);
                for (int i = 0; i < iters; ++i) v == 0 ? k::native_router_multi(dl, di, dw, n, ne, kt, st) : k::router_top10(dl, n, ne, kt, dig, dwg, st);
                cudaEventRecord(e1, st);
                ck(cudaEventSynchronize(e1), "bench");
                cudaEventElapsedTime(&ms[v], e0, e1);
            }
            std::printf("bench: %d x %d, %d rows: native %.2f us  generic %.2f us per launch\n", ne, kt, n,
                        1000.0f * ms[0] / iters, 1000.0f * ms[1] / iters);
        }
        for (void* p : {(void*) dl, (void*) dw, (void*) dw1, (void*) dwg, (void*) di, (void*) di1, (void*) dig}) cudaFree(p);
    }
    std::printf("%s\n", fail ? "NATIVE ROUTER PARITY FAILED" : "NATIVE ROUTER PARITY OK");
    return fail ? 1 : 0;
}
