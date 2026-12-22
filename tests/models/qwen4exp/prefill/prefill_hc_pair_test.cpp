#include "../../../exclusive_cuda.hpp"
#include "../../../../src/models/qwen4exp/prefill/hc_pair.hpp"
#include <bit>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <random>
#include <vector>

namespace P = qwada::prefill;
namespace Q = qwada::models::qwen4exp;
namespace K = qwada::kernels;
using qwada::core::WeightRef;
using P::detail::HcPair;

#define CHECK(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--exclusive-cuda" && !qwada::test::claim_cuda()) return 1;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    Q::active_shape_index_ref() = Q::kFlashShape;
    CHECK(!HcPair::supports(8192));
    Q::active_shape_index_ref() = Q::kA3bShape;
    CHECK(!HcPair::supports(6142) && !HcPair::supports(14337));

    constexpr int width = Q::kA3b.hc_dim(), rank = Q::kA3b.lr, max_rows = 14336;
    constexpr int outputs = rank + 4;
    P::Gemm gm;
    std::string err;
    CHECK(gm.init(nullptr, P::detail::GEMM_SCRATCH, err));
    HcPair pair;
    std::mt19937 rng(5831);
    std::vector<uint16_t> rows(max_rows * width), weights(outputs * width);
    for (auto* data : {&rows, &weights})
        for (auto& x : *data) x = (uint16_t) ((rng() & 0x83ff) | 0x3c00);
    uint16_t *x, *w, *tile;
    float* y;
    CHECK(cudaMalloc(&x, rows.size() * 2) == cudaSuccess);
    CHECK(cudaMalloc(&tile, 4096 * width * sizeof(uint16_t)) == cudaSuccess);
    CHECK(cudaMalloc(&w, weights.size() * 2) == cudaSuccess);
    CHECK(cudaMalloc(&y, max_rows * outputs * sizeof(float)) == cudaSuccess);
    CHECK(cudaMemcpy(x, rows.data(), rows.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(w, weights.data(), weights.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    auto weight = [](const uint16_t* p, int count) {
        WeightRef ref{};
        ref.data = p;
        ref.kind = qwada::core::WeightKind::Bf16InF32;
        ref.ne0 = width;
        ref.ne1 = count;
        return ref;
    };
    auto wd = weight(w, rank);
    const auto wi = weight(w + width * rank, 4);
    for (bool packed : {false, true}) {
        if (packed) {
            wd.data = K::hc8_adopt(w, rank, width);
            CHECK(wd.data);
        }
        for (int t : {6143, 8192, 8193, 10239, 13519, max_rows, 8192}) {
            CHECK(HcPair::supports(t));
            std::vector<float> ref(t * outputs), got(ref.size());
            const size_t bytes = ref.size() * sizeof(float);
            gm.bf16_w(x, (const uint16_t*) wd.data, y, t, rank, width);
            gm.bf16_w(x, (const uint16_t*) wi.data, y + t * rank, t, 4, width);
            CHECK(cudaMemcpy(ref.data(), y, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(cudaMemset(y, 0xff, bytes) == cudaSuccess);
            int64_t produced = 0;
            bool valid = true;
            auto input_rows = [&](int64_t row, int64_t count) {
                valid &= row == produced && count > 0 && count <= 4096;
                produced += count;
                if (!packed || !valid) return x + row * width;
                valid &= cudaMemcpyAsync(tile, x + row * width, count * width * sizeof(uint16_t),
                                         cudaMemcpyDeviceToDevice) == cudaSuccess;
                return tile;
            };
            CHECK(pair.run(gm, t, input_rows, wd, wi, y, y + t * rank));
            CHECK(valid && produced == t);
            CHECK(cudaMemcpy(got.data(), y, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(ref.data(), got.data(), bytes) == 0);
            if (!packed) {
                auto bf = [](uint16_t z) { return std::bit_cast<float>((uint32_t) z << 16); };
                for (int row : {0, 4095, 4096, t - 1}) {
                    for (int col : {0, rank - 1, rank, rank + 3}) {
                        double dot = 0, bound = 0;
                        for (int j = 0; j < width; ++j) {
                            double v = (double) bf(rows[row * width + j]) * bf(weights[col * width + j]);
                            dot += v;
                            bound += std::abs(v);
                        }
                        int k = col < rank ? row * rank + col : t * rank + row * 4 + col - rank;
                        CHECK(std::abs(got[k] - dot) < 1e-5 * bound);
                    }
                }
            }
        }
    }
    cudaFree(y);
    cudaFree(tile);
    cudaFree(w);
    cudaFree(x);
    std::printf("paired projections matched\n");
    return 0;
}
