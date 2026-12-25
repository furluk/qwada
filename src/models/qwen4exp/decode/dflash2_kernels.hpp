#pragma once

#include "qwada/models/qwen4exp/decode/dflash2.hpp"
#include "qwada/models/qwen4exp/kernels/verify_kernels.hpp"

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
// One draft may hold the blocks of several conversations, `per_block` rows each: what the kernels read of block b's.
struct BlockContext {
    const uint16_t *k[taps], *v[taps];
    float* partial;              // attention scratch
    const int32_t* draft_rows;   // its draft vocabulary, or null
    int32_t tiles;               // of DMTP's last layer in `partial`
    const float* first_head;     // DMTP: the MTP head input its first draft came from
};
constexpr int max_blocks = 8;
// Rows of a window over several conversations on their way into the rings.
struct StoreRows {
    struct Ring {
        uint16_t *k[taps], *v[taps];
        int capacity;   // the last layer's
    } ring[max_blocks];
    struct Row {
        int from, ring;
        int64_t pos;
    } row[kernels::kBatchMaxT];
    const uint16_t* norm[taps];
    int n, rows, layer;   // rows kept, rows projected per layer, the first projected layer
};
void store_rows(const StoreRows& rows, const uint16_t* x, int layers, bool dmtp, bool flash_next, cudaStream_t stream);
// Each block's first_head as BF16.
void first_heads(const BlockContext* blocks, uint16_t* out, int n, cudaStream_t stream);
// Copies each block's context rows, from row `first` on, into its map of `stride` ids.
void context_ids(const BlockContext* blocks, int32_t* maps, int stride, int first, int n, cudaStream_t stream);
void project_layers(const ContextLayers& layers, const uint16_t* x, uint16_t* scratch, int rows, cudaStream_t stream);
void append_context(const ContextLayers& layers, const uint16_t* x, uint16_t* scratch, int rows, int64_t pos,
                    cudaStream_t stream);
void project(const uint16_t* weight, const uint16_t* x, uint16_t* y, int rows, int out, int in,
             cudaStream_t stream);
void project_q4_k(const uint8_t* weight, const uint16_t* x, uint16_t* y, int rows, int out, int in,
                  uint8_t* scratch_q8, cudaStream_t stream);
// Up to `wide_rows` draft rows through weights that are decoded once, on tensor cores.
constexpr int wide_rows = 32;
void project_wide_q4(const void* weight, const uint16_t* x, uint16_t* y, int rows, int out, int in, cudaStream_t stream);
// The gate and up projections and their SwiGLU: `width` activations a row.
void swiglu_wide_q4(const void* gate_up, const uint16_t* x, uint16_t* y, int rows, int width, int in, cudaStream_t stream);
// Logits `stride` apart; output r reads matrix row map[r], or is -inf for a negative one.
void head_wide_q6(const void* weight, const int32_t* map, const uint16_t* x, float* y, int rows, int out, int in, int stride,
                  cudaStream_t stream);
// The hyper-connection read of rows [first, first + rows) of every block, packed in `out`. `previous` (or null) is the
// injection of the write still to do; `inject` (or null) gets this read's, from the rows after `down`'s.
struct HcRead {
    float* stack;
    const float *block_out, *previous, *norm;
    const uint16_t *down, *up;
    float* inject;
    uint16_t *xn, *low, *out;
    int first, rows;
};
void hc_read_wide(const HcRead& read, int blocks, cudaStream_t stream);
void capture_mean(const float* residual, uint16_t* out, int count, int slot, cudaStream_t stream);
void store_kv(const uint16_t* src, const uint16_t* norm, uint16_t* k, uint16_t* v, int rows,
              int64_t pos, bool flash_next, cudaStream_t stream);
void swiglu(const uint16_t* gate_up, uint16_t* dst, int rows, int width, cudaStream_t stream);
void capture(const float* rows, uint16_t* taps_out, int count, int slot, cudaStream_t stream);
void widen(const uint16_t* src, float* dst, int count, cudaStream_t stream);
// `per_block`: dst holds that many rows of each block, whose first row in src is left out.
void norm(const uint16_t* src, const uint16_t* weight, uint16_t* dst, int rows, cudaStream_t stream,
          bool centered = false, int width = H, int per_block = 0);
void conv(const uint16_t* src, const uint16_t* delta, const uint16_t* base, uint16_t* dst,
          int rows, bool post, uint16_t* residual, cudaStream_t stream, int width = H, int per_block = B);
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
             uint16_t* v, int rows, const int64_t* pos, cudaStream_t stream, bool flash_next = false, int per_block = B);
// `conf` (or null): each pick's softmax share among its candidates' scores.
void select_dev(const float* logits, const int* ids, const uint16_t* selector, const void* predecessor,
                const void* successor, const int32_t* anchor, int count, int* out, float* conf,
                cudaStream_t stream, const int32_t* map = nullptr, int stride = vocab, bool q4_codebooks = false,
                int blocks = 1, int anchor_stride = 1, int map_stride = 0);
void dmtp_context_kv(const uint16_t* src, const uint16_t* k_norm, uint16_t* k, uint16_t* v,
                     int rows, int64_t pos, int capacity, cudaStream_t stream);
void dmtp_qkv(const uint16_t* src, const uint16_t* q_norm, const uint16_t* k_norm, uint16_t* q, uint16_t* k,
              uint16_t* v, const int64_t* pos, cudaStream_t stream, int blocks = 1);
// Workspace size in FP32 elements for the full capacity captured by the graph.
size_t attention_workspace(int dimension, int capacity);
constexpr int attention_tile_cells = 64;
int attention_tiles(int capacity);
// `blocks`: the contexts and scratch of n blocks, in place of `context_k`, `context_v` and `partial`.
void attention_mma(const uint16_t* q, const uint16_t* k, const uint16_t* v, const uint16_t* context_k,
                   const uint16_t* context_v, int rows, int dimension, const int64_t* pos, int capacity,
                   bool full, float* partial, uint16_t* out, cudaStream_t stream, bool flash_next = false,
                   const BlockContext* blocks = nullptr, int layer = 0, int n = 1);
void dmtp_gate(uint16_t* attention, const uint16_t* gate, cudaStream_t stream, int blocks = 1);
void dmtp_condition_stack(const uint16_t* embedding, const uint16_t* delta, float* stack, cudaStream_t stream,
                          int blocks = 1);
}  // namespace qwada::core::dflash2
