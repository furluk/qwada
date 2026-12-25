#pragma once

#include "dflash2_kernels.hpp"
#include "dmtp_context.hpp"
#include "qwada/models/qwen4exp/decode/native_head.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <vector>

namespace qwada::core {

struct ConversationDraftPage;

namespace dflash2 {
inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
}

struct DFlash2::State {
    struct Conv {
        uint16_t* base;
        const void* projection;
    };
    struct Hc {
        float* norm;
        uint16_t *down, *up, *inject;
    };
    struct DmtpLayer {
        Hc attn_hc, mlp_hc;
        const uint8_t *qkv, *kv, *out, *gate, *attn_conv, *mlp_conv;
    };
    struct Dmtp {
        dflash2::DmtpContext prefix;
        // Only checkpoints own pages. Eviction must release their host memory.
        std::array<std::weak_ptr<const ConversationDraftPage>,
                   dflash2::DmtpContext::max_positions / dflash2::DmtpContext::page> saved{};
        const uint8_t* fc;
        std::array<DmtpLayer, dflash2::taps> layers{};
        Hc final_hc{};
        uint16_t *condition_norm, *condition_down, *condition_up;
        float *stack, *mix, *block_out, *inj, *lo, *rs, *xn, *first_head;
        uint16_t *gate, *condition;
    };
    struct Layer {
        Conv attn_conv, mlp_conv;
        uint16_t *input_norm, *post_attn_norm, *q_norm, *k_norm;
        const void *qkv, *out;
        const void *gate_up, *down;
    };
    // What the drafter knows of one conversation, with the inputs and results of its draft graphs.
    struct Conversation {
        std::array<uint16_t*, dflash2::taps> k{}, v{};   // context rings; DMTP's last layer keeps the whole prefix
        int64_t start = 0, end = -1;
        int64_t *pos_dev = nullptr, *host_pos = nullptr;
        int32_t *anchor_dev = nullptr, *host_anchor = nullptr;
        int32_t *block_ids = nullptr, *host_ids = nullptr, *host_drafts = nullptr;
        float* host_conf = nullptr;
        // The head scores the draft vocabulary's rows (base, context, added): the base and context rows, or all of
        // them for a while after a token only the added rows hold.  Unused context rows map to -1.
        int32_t *draft_rows = nullptr, *host_context = nullptr;
        int context_used = 0, context_flushed = 0;
        std::vector<uint8_t> noted;   // by token: it has a context row
        int tier = 0, tier_recent = 0;
        cudaGraphExec_t graphs[2][dflash2::B] = {};
    };
    // Scratch of one draft at a time.  The slots draft in their own, beside a prompt read in the main one.
    struct Work {
        uint16_t *context, *context_kv;
        uint16_t *residual, *normalized, *convolved, *delta, *qkv_rows, *q, *k, *v, *attn;
        uint16_t *gate_up, *activated = nullptr, *out, *selector_rows;
        float *x_f32, *attn_partial, *logits;
        uint8_t *x_q8, *candidate_scratch;
        unsigned* candidate_counters;
        int32_t *candidate_ids, *selected;
        float* selected_conf;
    };
    ~State();
    template <class T>
    T* allocate(size_t count) {
        T* ptr = nullptr;
        dflash2::check(cudaMalloc(&ptr, count * sizeof(T)));
        allocations.push_back(ptr);
        device_bytes += count * sizeof(T);
        return ptr;
    }
    template <class T>
    T* allocate_host(size_t count) {
        T* ptr = nullptr;
        dflash2::check(cudaHostAlloc(&ptr, count * sizeof(T), cudaHostAllocDefault));
        pinned.push_back(ptr);
        return ptr;
    }
    void init(const NativeHead& head, int slots);
    void init_work(Work& w, int context_cells);
    void init_conversation(Conversation& c);
    void init_vocabulary(const std::vector<int32_t>& rows);
    void resize_dmtp(int64_t cells);
    static void discard_graphs(Conversation& c);
    void project(const uint16_t* x, const void* weight, uint16_t* y, int rows, int out, int in,
                 uint8_t* x_q8, cudaStream_t stream);
    void append(Work& w, Conversation& c, const uint16_t* features, int64_t pos, int rows, cudaStream_t stream);
    void stage_params(Conversation& c, int32_t anchor, int64_t pos);
    void record_block_forward(Work& w, Conversation& c, int count);
    void record_dmtp(Work& w, Conversation& c, int count);
    void record_selector(Work& w, Conversation& c, const uint16_t* rows, const int32_t* first_id, int count);
    void capture(Work& w, Conversation& c, int count);
    void launch(Work& w, Conversation& c, int32_t anchor, int64_t pos, int count);
    Conversation& main() { return conversations.back(); }
    Conversation& at(int slot) { return slot < 0 ? main() : conversations.at((size_t) slot); }

    const NativeHead* head = nullptr;
    std::vector<void*> allocations;
    cudaStream_t stream = nullptr;
    std::vector<Conversation> conversations;   // one per slot, then the request path's
    Work work{}, slot_work{};
    bool cache_context = true;
    uint64_t context_key = 0;
    std::array<Layer, dflash2::taps> layers{};
    std::unique_ptr<Dmtp> dmtp;
    bool flash_next = false;
    dflash2::Shape shape = dflash2::a3b;
    size_t device_bytes = 0;
    bool q4_ffn = true, q4_projections = false, q4_codebooks = false;
    const void* fc = nullptr;
    uint16_t *hidden_norm, *final_norm, *selector;
    const void *predecessor, *successor;
    uint16_t *prefill_features, *verify_features;
    enum RowKind : uint8_t { kNone, kBase, kAdded };
    std::vector<uint8_t> kind;   // by token, empty when the head is scored whole
    int n_base = 0, n_rows = 0;
    void note(Conversation& c, int32_t token);
    void flush_context(Conversation& c);
    std::vector<void*> pinned;
};
}  // namespace qwada::core
