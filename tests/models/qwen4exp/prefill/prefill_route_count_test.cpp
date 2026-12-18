// prefill_route_count_test - the routed-entry histogram kernel against a plain host count, on random routing at the
// model's geometry (512 experts, 10 per token) for chunk widths from one token to a full prompt chunk, with ids outside
// [0, n_expert) mixed in (skipped).  Counts are integers, so the match is exact, and a layer's counts accumulate across
// chunks.  Prints the kernel's time and the id bytes read per second.  Exit 77 without a CUDA device.
#include "../../../exclusive_cuda.hpp"
#include "qwada/models/qwen4exp/prefill/kernels.hpp"
#include "qwada/models/qwen4exp/prefill/moe_fused.hpp"
#include "qwada/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {
namespace P = qwada::prefill;
namespace Q = qwada::models::qwen4exp;

void check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::printf("CUDA error: %s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

// Compare separate counting and grouping with the scan's accumulated counts, including empty experts.
int check_group(int experts, int k) {
    constexpr int tokens = 32768;
    const int n = tokens * k;
    int32_t *ids, *slot, *src;
    uint32_t *separate, *fused;
    void* scratch;
    check(cudaMalloc(&ids, n * sizeof(int32_t)));
    check(cudaMalloc(&slot, n * sizeof(int32_t)));
    check(cudaMalloc(&src, n * sizeof(int32_t)));
    check(cudaMalloc(&scratch, P::fused::group_bytes(n, experts)));
    const size_t bytes = experts * sizeof(uint32_t);
    check(cudaMalloc(&separate, bytes));
    check(cudaMalloc(&fused, bytes));
    check(cudaMemset(separate, 0, bytes));
    check(cudaMemset(fused, 0, bytes));

    std::mt19937 rng(41);
    std::vector<int32_t> picks(n);
    std::vector<uint32_t> expected(experts), got(experts), ref(experts);
    auto run = [&](int rows, bool combine) {
        if (!combine) P::route_count(ids, rows, separate, experts, nullptr);
        P::fused::group(ids, rows, k, experts, scratch, slot, src, nullptr, combine ? fused : nullptr);
    };
    int bad = 0;
    for (int t : {1, 37, 1024, tokens}) {
        for (int i = 0; i < t * k; ++i) {
            picks[i] = (int) (rng() % (t == 37 ? k : experts));
            ++expected[picks[i]];
        }
        check(cudaMemcpy(ids, picks.data(), t * k * sizeof(int32_t), cudaMemcpyHostToDevice));
        run(t * k, false);
        run(t * k, true);
        check(cudaMemcpy(ref.data(), separate, bytes, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got.data(), fused, bytes, cudaMemcpyDeviceToHost));
        if (expected != ref || expected != got) {
            std::printf("FAIL group counts: %d experts, T=%d\n", experts, t);
            ++bad;
        }
    }
    cudaEvent_t a, b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    constexpr int reps = 100;
    float us[2][5];
    for (int pass = 0; pass < 5; ++pass) {
        for (int j = 0; j < 2; ++j) {
            const int mode = (pass + j) & 1;
            run(n, mode != 0);
            check(cudaEventRecord(a));
            for (int i = 0; i < reps; ++i) run(n, mode != 0);
            check(cudaEventRecord(b));
            check(cudaEventSynchronize(b));
            float ms;
            check(cudaEventElapsedTime(&ms, a, b));
            us[mode][pass] = ms * 1000 / reps;
        }
    }
    for (auto& row : us) std::sort(row, row + 5);
    std::printf("group counts %d x %d T=%d: separate %.2f us, fused %.2f us, %.1f GB/s of ids\n",
                experts, k, tokens, us[0][2], us[1][2], n * sizeof(int32_t) / (us[1][2] * 1e3));
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    for (auto* p : {ids, slot, src}) check(cudaFree(p));
    check(cudaFree(scratch));
    check(cudaFree(separate));
    check(cudaFree(fused));
    return bad;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--exclusive-cuda") && !qwada::test::claim_cuda()) return 1;
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) return 77;
    constexpr int NE = 512, K = 10;
    std::mt19937 rng(11);
    std::uniform_int_distribution<int> id(-2, NE + 1);
    int bad = 0;
    int32_t* d_ids = nullptr;
    uint32_t* d_hist = nullptr;
    cudaMalloc((void**) &d_ids, 8192 * K * 4);
    cudaMalloc((void**) &d_hist, NE * 4);
    cudaMemset(d_hist, 0, NE * 4);
    std::vector<uint32_t> want(NE, 0), got(NE);
    for (int T : {1, 2, 7, 64, 255, 256, 1024, 4096, 8192}) {
        std::vector<int32_t> ids((size_t) T * K);
        for (auto& v : ids) v = id(rng);
        for (int32_t v : ids)
            if (v >= 0 && v < NE) ++want[(size_t) v];
        cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
        qwada::prefill::route_count(d_ids, (int64_t) T * K, d_hist, NE, nullptr);
        cudaDeviceSynchronize();
        cudaMemcpy(got.data(), d_hist, NE * 4, cudaMemcpyDeviceToHost);
        int diff = 0;
        for (int e = 0; e < NE; ++e) diff += got[(size_t) e] != want[(size_t) e];
        std::printf("route_count T=%d: %d of %d counts differ\n", T, diff, NE);
        bad += diff;
    }
    const int R = 2000, T = 1024;
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < R; ++i) qwada::prefill::route_count(d_ids, (int64_t) T * K, d_hist, NE, nullptr);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    const double us = 1000.0 * ms / R;
    std::printf("route_count microbench T=%d: %.2f us per call, %.1f GB/s of ids\n", T, us, (double) T * K * 4 / (us * 1e3));
    cudaFree(d_ids);
    cudaFree(d_hist);
    for (int i = 0; i < Q::kShapeCount; ++i) {
        Q::active_shape_index_ref() = i;
        bad += check_group(Q::active_shape().n_expert, Q::active_shape().top_k);
    }
    return bad != 0 ? 1 : 0;
}
