#pragma once

#include "dflash2_kernels.hpp"
#include "qwada/models/qwen4exp/decode/native_head.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <vector>

namespace qwada::core {

namespace dflash2 {
inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
}

struct DFlash2::State {
    struct Conv {
        uint16_t* base;
        uint16_t* projection;
    };
    struct Layer {
        Conv attn_conv, mlp_conv;
        uint16_t *input_norm, *post_attn_norm, *q_norm, *k_norm;
        uint16_t *qkv, *out, *gate_up, *down;
        uint16_t *context_k, *context_v;
    };
    ~State();
    template <class T>
    T* allocate(size_t count) {
        T* ptr = nullptr;
        dflash2::check(cudaMalloc(&ptr, count * sizeof(T)));
        allocations.push_back(ptr);
        return ptr;
    }
    template <class T>
    T* allocate_host(size_t count) {
        T* ptr = nullptr;
        dflash2::check(cudaHostAlloc(&ptr, count * sizeof(T), cudaHostAllocDefault));
        pinned.push_back(ptr);
        return ptr;
    }
    void init(const NativeHead& head);
    void project(const uint16_t* x, const uint16_t* weight, uint16_t* y, int rows, int out, int in,
                 cudaStream_t stream);
    void append(const uint16_t* features, int64_t pos, int rows, cudaStream_t stream);
    void block_forward(int32_t anchor, int64_t pos, int count, int32_t* drafts);
    void stage_params(int32_t anchor, int64_t pos);
    void record_block_forward(int count);
    void capture(int count);

    const NativeHead* head = nullptr;
    std::vector<void*> allocations;
    cudaStream_t stream = nullptr;
    int64_t start = 0, end = -1;
    std::array<Layer, dflash2::taps> layers{};
    uint16_t *fc, *hidden_norm, *final_norm, *selector, *predecessor, *successor;
    uint16_t *prefill_features, *verify_features, *context, *context_kv;
    uint16_t *residual, *normalized, *convolved, *delta, *qkv_rows, *q, *k, *v, *attn;
    uint16_t *gate_up, *activated, *out, *selector_rows;
    float *x_f32, *attn_partial, *logits;
    uint8_t* head_q8;
    int32_t *block_ids, *candidate_ids, *selected;
    int64_t *pos_dev = nullptr, *host_pos = nullptr;
    int32_t *anchor_dev = nullptr, *host_anchor = nullptr;
    int32_t *host_ids = nullptr, *host_drafts = nullptr;
    cudaGraphExec_t graphs[dflash2::B] = {};
    std::vector<void*> pinned;
};
}  // namespace qwada::core
