#pragma once

#include "qwada/models/qwen4exp/decode/dflash2.hpp"

#include <cuda_runtime_api.h>

namespace qwada::core::dflash2 {

constexpr int H = DFlash2::hidden;
constexpr int B = DFlash2::block;
constexpr int W = DFlash2::window;
constexpr int heads = 16;
constexpr int kv_heads = 2;
constexpr int dim = H / heads;
constexpr int kv = kv_heads * dim;
constexpr int ff = 6144;
constexpr int conv_groups = H / 16;
constexpr int conv_coeffs = 4 * conv_groups;
constexpr int rank = 256;
constexpr int top_k = 16;
constexpr int mask = 248077;
constexpr int vocab = 248320;
constexpr int taps = (int) DFlash2::capture_layers.size();
// The checkpoint layer IDs refer to outputs. Capture the residual at the following layer.
constexpr std::array<int, taps> flash_capture_layers = {6, 16, 26, 36, 46};
struct Shape {
    int width, intermediate, queries, keys;
    constexpr int q_width() const { return queries * dim; }
    constexpr int kv_width() const { return keys * dim; }
    constexpr int coeffs() const { return width / 4; }
};
constexpr Shape a3b{H, ff, heads, kv_heads};
constexpr Shape flash{2560, 7680, 32, 8};
constexpr int dmtp_dim = 256;
constexpr int dmtp_q = heads * dmtp_dim;
constexpr int dmtp_kv = kv_heads * dmtp_dim;
constexpr int dmtp_ff = 512;
constexpr int dmtp_mask = 248280;
constexpr int hc = 4;
constexpr std::array<int, taps> dmtp_capture_layers = {1, 11, 21, 31, 40};
// Head rows for tokens the draft vocabulary lacks, after its base rows; the prompt fills at most its share.
constexpr int context_rows = 512;
constexpr int context_prompt_rows = 384;

struct ContextLayers {
    struct Layer {
        const uint16_t *projection, *norm;
        uint16_t *keys, *values;
    } layer[taps];
};
void append_context(const ContextLayers& layers, const uint16_t* x, uint16_t* scratch, int rows, int64_t pos,
                    cudaStream_t stream);
void project(const uint16_t* weight, const uint16_t* x, uint16_t* y, int rows, int out, int in,
             cudaStream_t stream);
void project_q4_k(const uint8_t* weight, const uint16_t* x, uint16_t* y, int rows, int out, int in,
                  uint8_t* scratch_q8, cudaStream_t stream);
void capture_mean(const float* residual, uint16_t* out, int count, int slot, cudaStream_t stream);
void store_kv(const uint16_t* src, const uint16_t* norm, uint16_t* k, uint16_t* v, int rows,
              int64_t pos, bool flash_next, cudaStream_t stream);
void swiglu(const uint16_t* gate_up, uint16_t* dst, int rows, int width, cudaStream_t stream);
void capture(const float* rows, uint16_t* taps_out, int count, int slot, cudaStream_t stream);
void widen(const uint16_t* src, float* dst, int count, cudaStream_t stream);
void norm(const uint16_t* src, const uint16_t* weight, uint16_t* dst, int rows, cudaStream_t stream,
          bool centered = false, int width = H);
void conv(const uint16_t* src, const uint16_t* delta, const uint16_t* base, uint16_t* dst,
          int rows, bool post, uint16_t* residual, cudaStream_t stream, int width = H);
void conv_post_f32(const uint16_t* src, const uint16_t* delta, const uint16_t* base, float* dst,
                   int rows, float clip, cudaStream_t stream);
void qkv(const uint16_t* src, const uint16_t* q_norm, const uint16_t* k_norm, uint16_t* q, uint16_t* k,
         uint16_t* v, int rows, int64_t pos, cudaStream_t stream);
// `ids` index rows of `stride` logits; `map` (or null for the whole vocabulary) turns an index into its token id.
void select(const float* logits, const int* ids, const uint16_t* selector, const uint16_t* predecessor,
            const uint16_t* successor, int anchor, int count, int* out, cudaStream_t stream,
            const int32_t* map = nullptr, int stride = vocab);

// Device-side positions and a fixed tile count let a whole draft window be captured in one CUDA graph.
void qkv_dev(const uint16_t* src, const uint16_t* q_norm, const uint16_t* k_norm, uint16_t* q, uint16_t* k,
             uint16_t* v, int rows, const int64_t* pos, cudaStream_t stream, bool flash_next = false);
// `conf` (or null): each pick's softmax share among its candidates' scores.
void select_dev(const float* logits, const int* ids, const uint16_t* selector, const void* predecessor,
                const void* successor, const int32_t* anchor, int count, int* out, float* conf,
                cudaStream_t stream, const int32_t* map = nullptr, int stride = vocab, bool q4_codebooks = false);
void dmtp_context_kv(const uint16_t* src, const uint16_t* k_norm, uint16_t* k, uint16_t* v,
                     int rows, int64_t pos, int capacity, cudaStream_t stream);
void dmtp_qkv(const uint16_t* src, const uint16_t* q_norm, const uint16_t* k_norm, uint16_t* q, uint16_t* k,
              uint16_t* v, const int64_t* pos, cudaStream_t stream);
// Workspace size in FP32 elements for the full capacity captured by the graph.
size_t attention_workspace(int dimension, int capacity);
void attention_mma(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* context_k,
                   const uint16_t* context_v, int rows, int dimension, const int64_t* pos, int capacity,
                   bool full, float* partial, uint16_t* out, cudaStream_t stream, bool flash_next = false);
void dmtp_gate(uint16_t* attention, const uint16_t* gate, cudaStream_t stream);
void dmtp_condition_stack(const uint16_t* embedding, const uint16_t* delta, float* stack, cudaStream_t stream);
}  // namespace qwada::core::dflash2
