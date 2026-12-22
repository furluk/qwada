#pragma once

#include "layout.hpp"
#include "qwada/core/weights.hpp"
#include "qwada/models/qwen4exp/kernels/hc_fused.hpp"
#include <cublasLt.h>

namespace qwada::prefill::detail {

// Run both projections on each block of normalized rows while the rows are still hot.
// The down weights can occupy the start of the dequantization scratch throughout the pair.
class HcPair {
    static constexpr auto shape = models::qwen4exp::kA3b;
    static constexpr int64_t width = shape.hc_dim(), rank = shape.lr, tile = 4096;
    static constexpr int64_t weight_elems = width * rank;
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDescOpaque_t desc{};
    cublasLtMatrixLayoutOpaque_t weights[2]{}, input{}, output[2]{};
    cublasLtMatmulHeuristicResult_t plan[2]{};
    int64_t rows = 0;
    bool ready = false;

    // Choosing on the tile dimensions can change the split-K reduction order.
    bool setup(int64_t t) {
        if (rows == t) return ready;
        rows = t;
        ready = false;
        cublasLtMatmulPreferenceOpaque_t pref{};
        const auto trans = CUBLAS_OP_T;
        if ((!handle && cublasLtCreate(&handle)) ||
            cublasLtMatmulDescInit(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) ||
            cublasLtMatmulDescSetAttribute(&desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)) ||
            cublasLtMatmulPreferenceInit(&pref) ||
            cublasLtMatmulPreferenceSetAttribute(&pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &GEMM_WS, sizeof(GEMM_WS)) ||
            cublasLtMatrixLayoutInit(&input, CUDA_R_16BF, width, t, width)) return false;
        for (int i = 0; i < 2; ++i) {
            int found = 0;
            const int64_t n = i ? HC : rank;
            if (cublasLtMatrixLayoutInit(&weights[i], CUDA_R_16BF, width, n, width) ||
                cublasLtMatrixLayoutInit(&output[i], CUDA_R_32F, n, t, n) ||
                cublasLtMatmulAlgoGetHeuristic(handle, &desc, &weights[i], &input, &output[i], &output[i],
                                             &pref, 1, &plan[i], &found) || !found) return false;
        }
        ready = true;
        return true;
    }

public:
    HcPair() = default;
    HcPair(const HcPair&) = delete;
    HcPair& operator=(const HcPair&) = delete;
    ~HcPair() { if (handle) cublasLtDestroy(handle); }

    static bool supports(int64_t t) {
        return t >= 6143 && t <= 14336 && models::qwen4exp::shape_index() == models::qwen4exp::kA3bShape;
    }

    // A failed tile can be overwritten by the full projections on the same stream.
    template<class Input>
    bool run(Gemm& gm, int64_t t, Input input_rows, const core::WeightRef& wd,
             const core::WeightRef& wi, float* lo, float* inj) {
        if (wd.kind != core::WeightKind::Bf16InF32 || !wd.data || wd.ne0 != width || wd.ne1 != rank ||
            wi.kind != core::WeightKind::Bf16InF32 || !wi.data || wi.ne0 != width || wi.ne1 != HC ||
            !gm.scratch() || gm.scratch_elems() < weight_elems + (int64_t) (GEMM_WS / sizeof(uint16_t))) return false;
        kernels::Hc8View v;
        if ((kernels::hc8_view(wi.data, v) && v.owned) || !setup(t)) return false;
        const auto* down = gm.bf16_rows((const uint16_t*) wd.data, rank, width);
        if (!down) return false;
        const float alpha = 1, beta = 0;
        for (int64_t row = 0; row < t; row += tile) {
            const uint64_t count = std::min(tile, t - row);
            if (cublasLtMatrixLayoutSetAttribute(&input, CUBLASLT_MATRIX_LAYOUT_COLS, &count, sizeof(count))) return false;
            const uint16_t* x = input_rows(row, (int64_t) count);
            for (int i = 0; i < 2; ++i) {
                float* dst = i ? inj + row * HC : lo + row * rank;
                if (cublasLtMatrixLayoutSetAttribute(&output[i], CUBLASLT_MATRIX_LAYOUT_COLS, &count, sizeof(count)) ||
                    cublasLtMatmul(handle, &desc, &alpha, i ? wi.data : down, &weights[i], x, &input,
                                   &beta, dst, &output[i], dst, &output[i], &plan[i].algo, gm.scratch() + weight_elems,
                                   GEMM_WS, (cudaStream_t) gm.stream())) return false;
            }
        }
        return true;
    }
};

}  // namespace qwada::prefill::detail
