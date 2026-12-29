#include "dflash2_state.hpp"

#include "qwada/log.hpp"
#include "qwada/ggml/ggml.h"
#include "qwada/kernels/elementwise.hpp"
#include "qwada/kernels/native_mmvq.hpp"
#include "qwada/kernels/sampler.hpp"
#include "qwada/models/qwen4exp/kernels/draft_projection.hpp"
#include "qwada/models/qwen4exp/kernels/q80_vhead.hpp"
#include "qwada/models/qwen4exp/decode/verify.hpp"

#include "qwada/core/conversation_cache.hpp"

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <stdexcept>

namespace qwada::core {
using namespace dflash2;

DFlash2::DFlash2() = default;
DFlash2::~DFlash2() = default;

DFlash2::State::~State() {
    for (auto& c : conversations) {
        if (c.stream) cudaStreamSynchronize(c.stream);
        discard_graphs(c);
    }
    if (batch.stream) cudaStreamSynchronize(batch.stream);
    for (auto& [key, graph] : batch.graphs) cudaGraphExecDestroy(graph);
    for (void* ptr : allocations) cudaFree(ptr);
    for (void* ptr : pinned) cudaFreeHost(ptr);
    for (auto& c : conversations) {
        if (c.stream) cudaStreamDestroy(c.stream);
    }
    if (batch.stream) cudaStreamDestroy(batch.stream);
}

void DFlash2::State::discard_graphs(Conversation& c) {
    for (auto& tier_graphs : c.graphs)
        for (auto& graph : tier_graphs) if (graph) {
            cudaGraphExecDestroy(graph);
            graph = nullptr;
        }
}

void DFlash2::State::resize_dmtp(Conversation& c, int64_t cells) {
    auto& prefix = *c.prefix;
    const int previous = prefix.cap;
    std::string err;
    if (!prefix.resize(cells, err)) {
        log::warn("qwada dflash2", "DMTP using native MTP: %s", err.c_str());
        prefix.active = false;
        c.end = -1;
    }
    if (previous == prefix.cap) return;
    // The captured full-attention grid and partial strides depend on the backed prefix.
    discard_graphs(c);
    log::info("qwada dflash2", "DMTP mapped %d cells, %llu MiB", prefix.cap,
              (unsigned long long) (prefix.arena.mapped_bytes() >> 20));
}

void DFlash2::State::init(const NativeHead& native, int slots) {
    if (!native.loaded() || native_embed() == nullptr)
        throw std::runtime_error("the target must provide its native token embedding and output head");
    const int h = shape.width;
    head = &native;
    conversations.resize((size_t) slots + 1);
    for (auto& c : conversations) init_conversation(c, slots == 0);
    if (dmtp && main().prefix->arena.valid())
        log::info("qwada dflash2", "DMTP mapped %d cells, %llu MiB%s", main().prefix->cap,
                  (unsigned long long) (main().prefix->arena.mapped_bytes() >> 20), slots > 0 ? " per conversation" : "");
    // A lone conversation's prompt taps share its attention scratch.
    prefill_features = slots == 0 ? reinterpret_cast<uint16_t*>(main().attn_partial)
                                  : allocate<uint16_t>((size_t) W * h * taps);
    verify_features = allocate<uint16_t>((size_t) (slots == 0 ? B : kernels::kBatchMaxT) * h * taps);
    // The context projection consumes the captured features before the layer projections need their scratch.
    static_assert(2 * flash.kv_width() <= flash.width && 2 * kv <= H);
    prompt.kv = dmtp ? allocate<uint16_t>(W * 2 * dmtp_kv) : prefill_features;
    prompt.hidden = allocate<uint16_t>((size_t) W * h);
}

void DFlash2::State::init_conversation(Conversation& c, bool holds_taps) {
    check(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking));
    const size_t cells = (size_t) W * (dmtp ? dmtp_kv : shape.kv_width());
    for (int i = 0; i < taps - (dmtp ? 1 : 0); ++i) {
        c.k[i] = allocate<uint16_t>(cells);
        c.v[i] = allocate<uint16_t>(cells);
    }
    if (dmtp && c.prefix->arena.valid()) {
        c.k.back() = reinterpret_cast<uint16_t*>(c.prefix->arena.array(0));
        c.v.back() = reinterpret_cast<uint16_t*>(c.prefix->arena.array(1));
        c.attn_partial = reinterpret_cast<float*>(c.prefix->arena.array(2));
    } else {
        if (dmtp) {
            const size_t all = (size_t) c.prefix->cap * dmtp_kv;
            c.k.back() = allocate<uint16_t>(all);
            c.v.back() = allocate<uint16_t>(all);
        }
        const size_t elems = dmtp ? attention_workspace(dmtp_dim, std::max(c.prefix->cap, W))
                                  : attention_workspace(dim, W) * shape.queries / heads;
        c.attn_partial = allocate<float>(holds_taps ? std::max(elems, (size_t) W * shape.width * taps / 2) : elems);
    }
    c.pos_dev = allocate<int64_t>(1);
    c.anchor_dev = allocate<int32_t>(1);
    c.block_ids = allocate<int32_t>(B);
    c.host_pos = allocate_host<int64_t>(1);
    c.host_anchor = allocate_host<int32_t>(1);
    c.host_ids = allocate_host<int32_t>(B);
    c.host_drafts = allocate_host<int32_t>(B - 1);
    c.host_conf = allocate_host<float>(B - 1);
}

void DFlash2::State::init_vocabulary(const std::vector<int32_t>& rows) {
    for (auto& c : conversations) {
        c.draft_rows = allocate<int32_t>(rows.size());
        check(cudaMemcpy(c.draft_rows, rows.data(), rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        c.host_context = allocate_host<int32_t>(context_rows);
        c.noted.assign(vocab, 0);
    }
}

// Scratch for `blocks` blocks with `head_cols` scored rows in all over `head_rows` rows of the head.
void DFlash2::State::init_work(Work& w, int blocks, int head_cols, int head_rows) {
    const int h = shape.width, all = blocks * B;
    const int q_width = dmtp ? dmtp_q : shape.q_width();
    const int kv_width = dmtp ? dmtp_kv : shape.kv_width();
    w.residual = allocate<uint16_t>(all * h);
    w.normalized = allocate<uint16_t>(all * h);
    w.convolved = allocate<uint16_t>(all * h);
    w.delta = allocate<uint16_t>(all * shape.coeffs());
    w.qkv_rows = allocate<uint16_t>(all * (q_width + 2 * kv_width));
    w.q = allocate<uint16_t>(all * q_width);
    w.k = allocate<uint16_t>(all * kv_width);
    w.v = allocate<uint16_t>(all * kv_width);
    w.attn = allocate<uint16_t>(all * q_width);
    w.out = allocate<uint16_t>(all * h);
    if (!q4_ffn) w.gate_up = allocate<uint16_t>(all * 2 * shape.intermediate);
    w.activated = allocate<uint16_t>(all * (dmtp ? dmtp_ff : shape.intermediate));
    w.selector_rows = allocate<uint16_t>(head_cols * rank);
    w.x_f32 = allocate<float>(all * h);
    w.logits = allocate<float>((size_t) head_cols * head_rows);
    if (blocks == 1 && q4_projections) w.x_q8 = allocate<uint8_t>(kernels::native_q8_1_bytes(taps * h, B));   // context
    else if (!n_rows) w.x_q8 = allocate<uint8_t>(blocks * kernels::native_q8_1_bytes(h, B));   // the whole head
    w.candidate_ids = allocate<int32_t>(head_cols * top_k);
    w.candidate_scratch = allocate<uint8_t>(kernels::top_logit_scratch_bytes(head_cols, head_rows));
    w.candidate_counters = allocate<unsigned>(head_cols);
    check(cudaMemset(w.candidate_counters, 0, head_cols * sizeof(unsigned)));
    w.selected = allocate<int32_t>(head_cols);
    w.selected_conf = allocate<float>(head_cols);
    if (dmtp) {
        w.stack = allocate<float>(all * hc * H);
        w.block_out = allocate<float>(all * H);
        w.inj = allocate<float>(2 * all * hc);
        w.low = allocate<uint16_t>(all * rank);
        w.xn = allocate<uint16_t>(all * hc * H);
        if (blocks == 1) w.first_head = allocate<float>(H);
        w.gate = allocate<uint16_t>(all * dmtp_q);
        w.condition = allocate<uint16_t>(blocks * H);
    }
}

void DFlash2::State::project(const uint16_t* x, const void* w, uint16_t* y, int rows, int n, int in,
                             uint8_t* x_q8, cudaStream_t s) {
    if (!q4_projections) {
        dflash2::project(static_cast<const uint16_t*>(w), x, y, rows, n, in, s);
        return;
    }
    // The MMVQ scratch holds a single verification block, even for a long prompt.
    for (int r = 0; r < rows; r += B)
        project_q4_k(static_cast<const uint8_t*>(w), x + r * in, y + r * n, std::min(B, rows - r), n, in, x_q8, s);
}

void DFlash2::State::append(Conversation& c, const uint16_t* features, int64_t pos, int rows, cudaStream_t s) {
    if (rows == 0) return;
    auto& w = work;
    const auto& out = prompt;
    if (dmtp) {
        if (!extend_prefix(c, pos, rows)) return;
        const auto& prefix = *c.prefix;
        // Each local ring only needs the suffix that survives this append. Keep whole verification groups.
        const int local_start = std::max(0, rows - W) / B * B;
        constexpr int batch = 256;
        static_assert(batch * taps * H / 32 * 36 <= (W - batch) * 2 * dmtp_kv * sizeof(uint16_t));
        const int limit = kernels::native_mmvq_multi_exact() ? batch : B;
        for (int r = 0; r < rows;) {
            const bool prefix_only = r < local_start;
            const int left = (prefix_only ? local_start : rows) - r;
            const int n = left < B ? left : std::min(limit, left / B * B);
            // The unused tail of the KV output buffer holds the packed prompt columns.
            auto* packed = n > B ? reinterpret_cast<uint8_t*>(out.kv + batch * 2 * dmtp_kv) : w.x_q8;
            const auto project_rows = n > B ? kernels::draft_q4_k_prompt : kernels::draft_q4_k_mmvq;
            kernels::native_quantize_q8_1_bf16(features + (size_t) r * taps * H, packed, n * taps * H, 1, s);
            project_rows(dmtp->fc, packed, out.hidden, taps * H, H, n, s);
            norm(out.hidden, hidden_norm, out.hidden, n, s, true);
            kernels::native_quantize_q8_1_bf16(out.hidden, packed, n * H, 1, s);
            for (int i = prefix_only ? taps - 1 : 0; i < taps; ++i) {
                const auto& layer = layers[i];
                project_rows(dmtp->layers[i].kv, packed, out.kv, H, 2 * dmtp_kv, n, s);
                dmtp_context_kv(out.kv, layer.k_norm, c.k[i], c.v[i], n,
                                 pos + r, i == taps - 1 ? prefix.cap : W, s);
            }
            r += n;
        }
    } else {
        const int h = shape.width, keys = shape.kv_width();
        project(features, fc, out.hidden, rows, h, taps * h, w.x_q8, s);
        norm(out.hidden, hidden_norm, out.hidden, rows, s, false, h);
        if (!flash_next && !q4_projections) {
            ContextLayers batch;
            for (int i = 0; i < taps; ++i) {
                const auto& l = layers[i];
                batch.layer[i] = {static_cast<const uint16_t*>(l.qkv) + H * H, l.k_norm, c.k[i], c.v[i]};
            }
            append_context(batch, out.hidden, out.kv, rows, pos, s);
        } else {
            // Reuse each block of quantized activations across all five K/V projections.
            const size_t offset = shape.q_width() * (q4_projections ? ggml_row_size(GGML_TYPE_Q4_K, h) : h * sizeof(uint16_t));
            for (int r = 0; r < rows; r += B) {
                const int n = std::min(B, rows - r);
                if (q4_projections) kernels::native_quantize_q8_1_bf16(out.hidden + r * h, w.x_q8, h, n, s);
                for (int i = 0; i < taps; ++i) {
                    const auto& l = layers[i];
                    const auto* weight = static_cast<const uint8_t*>(l.qkv) + offset;
                    if (q4_projections) kernels::draft_q4_k_mmvq(weight, w.x_q8, out.kv, h, 2 * keys, n, s);
                    else project(out.hidden + r * h, weight, out.kv, n, 2 * keys, h, w.x_q8, s);
                    store_kv(out.kv, l.k_norm, c.k[i], c.v[i], n, pos + r, flash_next, s);
                }
            }
        }
    }
    check(cudaGetLastError());
    advance(c, pos, rows);
}

void DFlash2::State::advance(Conversation& c, int64_t pos, int rows) {
    if (c.end != pos) c.start = pos;
    c.end = pos + rows;
    if (!dmtp) c.start = std::max(c.start, c.end - W);
}

// Backs `rows` more cells of the DMTP prefix; false when the conversation goes on without it.
bool DFlash2::State::extend_prefix(Conversation& c, int64_t pos, int rows) {
    auto& prefix = *c.prefix;
    if (!prefix.active) return false;
    if ((pos != 0 && pos != c.end) || !prefix.fits(pos + rows)) {
        prefix.active = false;
        c.end = -1;
        resize_dmtp(c, 0);
        return false;
    }
    if (pos + rows > prefix.cap) resize_dmtp(c, pos + rows);
    return prefix.active;
}

void DFlash2::State::set_ids(int32_t* ids, int32_t anchor, int32_t first_draft) const {
    std::fill_n(ids, B, mask);
    ids[0] = anchor;
    if (dmtp) {
        ids[1] = first_draft;
        for (int i = 2; i < B; ++i) ids[i] = dmtp_mask + i - 1;
    }
}

namespace {
template<class Conversation>
void copy_params(const Conversation& c, cudaStream_t s) {
    check(cudaMemcpyAsync(c.pos_dev, c.host_pos, sizeof(int64_t), cudaMemcpyHostToDevice, s));
    check(cudaMemcpyAsync(c.anchor_dev, c.host_anchor, sizeof(int32_t), cudaMemcpyHostToDevice, s));
    check(cudaMemcpyAsync(c.block_ids, c.host_ids, B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
}
// Calls launch(first row, rows) for as many rows as one kernel takes.
template <class F>
void wide_groups(int rows, F launch) {
    for (int r = 0; r < rows; r += wide_rows) launch(r, std::min(wide_rows, rows - r));
}
}

void DFlash2::State::project_rows(const uint16_t* x, const void* weight, uint16_t* y, int rows, int out, int in, bool q4,
                                  cudaStream_t s) {
    if (!q4) {
        dflash2::project(static_cast<const uint16_t*>(weight), x, y, rows, out, in, s);
        return;
    }
    wide_groups(rows, [&](int r, int n) {
        project_wide_q4(weight, x + (size_t) r * in, y + (size_t) r * out, n, out, in, s);
    });
}

void DFlash2::State::record_ffn(const Layer& layer, const Work& w, int rows, int width, cudaStream_t s) {
    const int h = shape.width;
    if (q4_ffn) {
        wide_groups(rows, [&](int r, int n) {
            swiglu_wide_q4(layer.gate_up, w.convolved + (size_t) r * h, w.activated + (size_t) r * width, n, width, h, s);
        });
    } else {
        project_rows(w.convolved, layer.gate_up, w.gate_up, rows, 2 * width, h, false, s);
        swiglu(w.gate_up, w.activated, rows, width, s);
    }
    project_rows(w.activated, layer.down, w.out, rows, h, width, q4_ffn, s);
}

void DFlash2::State::record_block_forward(const Frame& f) {
    if (dmtp) {
        record_dmtp(f);
        return;
    }
    const auto& w = f.w;
    const auto stream = f.stream;
    const int all = f.blocks * f.rows;
    const int h = shape.width, width = shape.intermediate, queries = shape.q_width();
    native_embed()->gather_dev(f.ids, all, w.x_f32, stream);
    kernels::f32_to_bf16_bulk(w.x_f32, w.residual, all * h, stream);
    for (int i = 0; i < taps; ++i) {
        const auto& layer = layers[i];
        auto apply_conv = [&](const Conv& weights, const uint16_t* input_norm) {
            norm(w.residual, input_norm, w.normalized, all, stream, false, h);
            project_rows(w.normalized, weights.projection, w.delta, all, shape.coeffs(), h, q4_projections, stream);
            conv(w.normalized, w.delta, weights.base, w.convolved, all, false, nullptr, stream, h, f.rows);
        };
        apply_conv(layer.attn_conv, layer.input_norm);
        project_rows(w.convolved, layer.qkv, w.qkv_rows, all, queries + 2 * shape.kv_width(), h, q4_projections, stream);
        qkv_dev(w.qkv_rows, layer.q_norm, layer.k_norm, w.q, w.k, w.v, all, f.pos, stream, flash_next, f.rows);
        attention_mma(w.q, w.k, w.v, f.own ? f.own->k[i] : nullptr, f.own ? f.own->v[i] : nullptr, f.rows, dim, f.pos, W,
                      false, f.own ? f.own->attn_partial : nullptr, w.attn, stream, flash_next, f.contexts, i, f.blocks);
        project_rows(w.attn, layer.out, w.out, all, h, queries, q4_projections, stream);
        conv(w.out, w.delta, layer.attn_conv.base, nullptr, all, true, w.residual, stream, h, f.rows);

        apply_conv(layer.mlp_conv, layer.post_attn_norm);
        record_ffn(layer, w, all, width, stream);
        conv(w.out, w.delta, layer.mlp_conv.base, nullptr, all, true, w.residual, stream, h, f.rows);
    }
    norm(w.residual, final_norm, w.normalized, f.blocks * f.count, stream, false, h, f.count);
    record_selector(f, w.normalized, f.count);
}

// The logits of every block's `count` rows, `stride` apart.
void DFlash2::State::record_head(const Frame& f, const uint16_t* states, int count, int stride) {
    const auto& w = f.w;
    const auto s = f.stream;
    const int h = shape.width, cols = f.blocks * count;
    if (!f.maps) {
        kernels::native_quantize_q8_1_bf16(states, w.x_q8, cols * h, 1, s);
        for (int c = 0; c < cols; c += B) {
            const auto* x = w.x_q8 + c / B * kernels::native_q8_1_bytes(h, B);
            float* y = w.logits + (size_t) c * stride;
            const int n = std::min(B, cols - c);
            if (head->planes()) kernels::q80p_mmvq(head->weights(), x, y, h, vocab, n, s);
            else kernels::native_mmvq(head->type(), head->weights(), x, y, h, vocab, n, s);
        }
        return;
    }
    auto score = [&](const int32_t* map, int block, int columns, int first, int rows) {
        head_wide_q6(head->weights(), map + first, states + (size_t) block * count * h,
                     w.logits + (size_t) block * count * stride + first, columns, rows, h, stride, s);
    };
    if (f.blocks == 1) {
        score(f.maps, 0, count, 0, stride);
        return;
    }
    // Every block scores the same base and added rows, and context rows of its own.
    score(f.maps, 0, cols, 0, n_base);
    if (f.tier) score(f.maps, 0, cols, n_base + context_rows, n_rows - n_base - context_rows);
    for (int b = 0; b < f.blocks; ++b) score(f.maps + (size_t) b * f.map_stride, b, count, n_base, context_rows);
}

void DFlash2::State::record_selector(const Frame& f, const uint16_t* states, int count) {
    const auto& w = f.w;
    const auto stream = f.stream;
    const int cols = f.blocks * count;
    const int n = f.maps ? (f.tier ? n_rows : n_base + context_rows) : vocab;
    record_head(f, states, count, n);
    kernels::top_logit_ids(w.logits, cols, n, top_k, w.candidate_ids, w.candidate_scratch, w.candidate_counters, stream);
    dflash2::project(selector, states, w.selector_rows, cols, rank, shape.width, stream);
    select_dev(w.logits, w.candidate_ids, w.selector_rows, predecessor, successor, f.anchor, count, w.selected,
               w.selected_conf, stream, f.maps, n, q4_codebooks, f.blocks, f.anchor_stride, f.map_stride);
    check(cudaGetLastError());
}

void DFlash2::State::record_dmtp(const Frame& f) {
    const auto& w = f.w;
    const auto stream = f.stream;
    const int all = f.blocks * B;
    // The draft always attends to all eight query rows, even when fewer proposals are scored.
    auto read = [&](const Hc& mix, const float* previous, float* inject, int first, int rows) {
        hc_read_wide({w.stack, w.block_out, previous, mix.norm, mix.down, mix.up, inject, w.xn, w.low, w.normalized, first, rows},
                     f.blocks, stream);
    };
    auto q4 = [&](const void* weight, const uint16_t* x, uint16_t* y, int n, int in) {
        project_rows(x, weight, y, all, n, in, true, stream);
    };
    native_embed()->gather_dev(f.ids, all, w.x_f32, stream);
    kernels::f32_to_bf16_bulk(w.x_f32, w.residual, all * H, stream);
    if (f.contexts) first_heads(f.contexts, w.condition, f.blocks, stream);
    else kernels::f32_to_bf16_bulk(w.first_head, w.condition, H, stream);
    norm(w.condition, dmtp->condition_norm, w.condition, f.blocks, stream);
    // The conditioner stays BF16 even when the block projections use Q4_K.
    dflash2::project(dmtp->condition_down, w.condition, w.gate, f.blocks, rank, H, stream);
    dflash2::project(dmtp->condition_up, w.gate, w.condition, f.blocks, H, rank, stream);
    dmtp_condition_stack(w.residual, w.condition, w.stack, stream, f.blocks);
    float* const attn_inj = w.inj;
    float* const mlp_inj = w.inj + all * hc;
    for (int i = 0; i < taps; ++i) {
        const auto& layer = layers[i];
        const auto& dl = dmtp->layers[i];
        read(dl.attn_hc, i > 0 ? mlp_inj : nullptr, attn_inj, 0, B);
        q4(dl.attn_conv, w.normalized, w.delta, conv_coeffs, H);
        conv(w.normalized, w.delta, layer.attn_conv.base, w.convolved, all, false, nullptr, stream);
        q4(dl.qkv, w.convolved, w.qkv_rows, dmtp_q + 2 * dmtp_kv, H);
        dmtp_qkv(w.qkv_rows, layer.q_norm, layer.k_norm, w.q, w.k, w.v, f.pos, stream, f.blocks);
        attention_mma(w.q, w.k, w.v, f.own ? f.own->k[i] : nullptr, f.own ? f.own->v[i] : nullptr, B, dmtp_dim, f.pos,
                      f.cells, i == taps - 1, f.own ? f.own->attn_partial : nullptr, w.attn, stream, false, f.contexts, i,
                      f.blocks);
        q4(dl.gate, w.convolved, w.gate, dmtp_q, H);
        dmtp_gate(w.attn, w.gate, stream, f.blocks);
        q4(dl.out, w.attn, w.out, H, dmtp_q);
        conv_post_f32(w.out, w.delta, layer.attn_conv.base, w.block_out, all, 0, stream);

        read(dl.mlp_hc, attn_inj, mlp_inj, 0, B);
        q4(dl.mlp_conv, w.normalized, w.delta, conv_coeffs, H);
        conv(w.normalized, w.delta, layer.mlp_conv.base, w.convolved, all, false, nullptr, stream);
        record_ffn(layer, w, all, dmtp_ff, stream);
        conv_post_f32(w.out, w.delta, layer.mlp_conv.base, w.block_out, all, 1000.0f, stream);
    }
    read(dmtp->final_hc, mlp_inj, nullptr, 1, f.count - 1);
    record_selector(f, w.normalized, f.count - 1);
}

void DFlash2::State::capture(Conversation& c, int count) {
    const auto stream = c.stream;
    auto& exec = c.graphs[c.tier][count];
    if (exec) return;
    // Flash-Next and DMTP have non-causal draft attention, so all mask rows must participate.
    const Frame f{work, stream, 1, flash_next || dmtp ? B : count + 1, count, c.tier, c.block_ids,
                  dmtp ? c.block_ids + 1 : c.anchor_dev, 1, c.pos_dev, c.draft_rows, 0, &c, nullptr, dmtp ? c.prefix->cap : W};
    copy_params(c, stream);
    record_block_forward(f);   // warm up the first launch before capture
    check(cudaStreamSynchronize(stream));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    copy_params(c, stream);
    record_block_forward(f);
    const int prefix = dmtp ? 1 : 0;
    check(cudaMemcpyAsync(c.host_drafts + prefix, work.selected, (size_t) (count - prefix) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(c.host_conf + prefix, work.selected_conf, (size_t) (count - prefix) * sizeof(float),
                          cudaMemcpyDeviceToHost, stream));
    end_capture(stream, exec);
}

// The rows a new token gets of its own, and the head rows its conversation's next draft scores.
void DFlash2::State::note_drafted(Conversation& c, int32_t anchor, int32_t first_draft, cudaStream_t s) {
    if (!n_rows) return;
    auto added = [&](int32_t token) { return token >= 0 && token < vocab && kind[(size_t) token] == kAdded; };
    if (added(anchor) || (dmtp && added(first_draft))) c.tier_recent = 32;
    c.tier = c.tier_recent > 0 ? 1 : 0;
    if (c.tier_recent > 0) --c.tier_recent;
    note(c, anchor);
    if (dmtp) note(c, first_draft);
    flush_context(c, s);
}

// The draft graph for `count` drafts after `anchor` at `pos`; with DMTP host_drafts[0] is the caller's first draft.
void DFlash2::State::launch(Conversation& c, int32_t anchor, int64_t pos, int count) {
    note_drafted(c, anchor, c.host_drafts[0], c.stream);
    set_ids(c.host_ids, anchor, c.host_drafts[0]);
    *c.host_pos = pos;
    *c.host_anchor = anchor;
    capture(c, count);
    check(cudaGraphLaunch(c.graphs[c.tier][count], c.stream));
}

uint64_t DFlash2::prefix_bytes(int64_t cells, int slot) const {
    return state_->dmtp ? state_->at(slot).prefix->backing(cells) : 0;
}

void DFlash2::limit_prefix(uint64_t bytes, int slot) {
    if (state_->dmtp) state_->at(slot).prefix->budget = bytes;
}

uint64_t DFlash2::prefix_grant(int slot) const { return state_->dmtp ? state_->at(slot).prefix->budget : 0; }

uint64_t DFlash2::prefix_grants() const {
    uint64_t sum = 0;
    if (state_->dmtp)
        for (const auto& c : state_->conversations) sum += c.prefix->budget;
    return sum;
}

bool DFlash2::wants_grant(int64_t cells, int slot) {
    if (!state_->dmtp) return false;
    auto& prefix = *state_->at(slot).prefix;
    cells = std::min<int64_t>(cells, prefix.limit);
    if (!prefix.active || cells <= prefix.asked || prefix.backing(cells) <= prefix.budget) return false;
    prefix.asked = cells + DmtpContext::page;
    return true;
}

void DFlash2::trim_store(int slot, int64_t cells) {
    auto& c = state_->at(slot);
    if (c.end > cells) c.end = -1;
    if (state_->dmtp && cells < c.prefix->cap) state_->resize_dmtp(c, cells);
}

void DFlash2::prepare_request(int64_t n, bool reset, bool images) {
    State& s = *state_;
    auto& c = s.main();
    if (reset) {
        c.start = 0;
        c.end = -1;
        c.tier_recent = 0;
        c.saved = {};
    }
    if (!s.dmtp) return;
    auto& prefix = *c.prefix;
    prefix.active = !images && prefix.fits(n);
    prefix.asked = 0;
    // Return unused backing before the target sizes its own KV pools.
    const int64_t keep = prefix.active ? std::min<int64_t>(n, prefix.cap) : 0;
    if (c.end > keep) c.end = -1;
    s.resize_dmtp(c, keep);
}

void DFlash2::State::note(Conversation& c, int32_t token) {
    if (token < 0 || token >= vocab || kind[(size_t) token] != kNone || c.noted[(size_t) token] ||
        c.context_used == context_rows) return;
    c.noted[(size_t) token] = 1;
    c.host_context[c.context_used++] = token;
}

// The noted tokens' ids into their context rows, ahead of the draft graph on its stream.
void DFlash2::State::flush_context(Conversation& c, cudaStream_t s) {
    if (c.context_flushed == c.context_used) return;
    check(cudaMemcpyAsync(c.draft_rows + n_base + c.context_flushed, c.host_context + c.context_flushed,
                          (size_t) (c.context_used - c.context_flushed) * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    c.context_flushed = c.context_used;
}

void DFlash2::begin_request(const int64_t* prompt, int64_t n, int64_t resume) {
    State& s = *state_;
    auto& c = s.main();
    if (s.dmtp && resume > 0 && c.end != resume) {
        c.prefix->active = false;
        s.resize_dmtp(c, 0);
    }
    if (!active() || !s.n_rows) return;
    // the pinned ids of the last request's copies are reused; a failure here shows at the next draft
    (void) cudaStreamSynchronize(c.stream);
    if (c.context_used > 0)
        (void) cudaMemsetAsync(c.draft_rows + s.n_base, 0xff, (size_t) c.context_used * sizeof(int32_t), c.stream);
    std::fill(c.noted.begin(), c.noted.end(), (uint8_t) 0);
    c.context_used = c.context_flushed = 0;
    // the prompt's latest such tokens, which the reply is likelier to repeat
    auto lacks = [&](int64_t t) { return t >= 0 && t < vocab && s.kind[(size_t) t] == State::kNone; };
    int64_t from = 0;
    int distinct = 0;
    for (int64_t i = n - 1; i >= 0; --i) {
        const int64_t t = prompt[i];
        if (!lacks(t) || c.noted[(size_t) t]) continue;
        if (distinct == context_prompt_rows) { from = i + 1; break; }
        c.noted[(size_t) t] = 1;
        ++distinct;
    }
    std::fill(c.noted.begin(), c.noted.end(), (uint8_t) 0);
    for (int64_t i = from; i < n; ++i) s.note(c, (int32_t) prompt[i]);
}
bool DFlash2::uses_mtp() const { return state_->dmtp != nullptr; }
bool DFlash2::active(int slot) const { return !state_->dmtp || state_->at(slot).prefix->active; }
bool DFlash2::ready(int64_t next, int slot) const {
    const auto& c = state_->at(slot);
    return active(slot) && c.end == next && c.start <= (uses_mtp() ? 0 : std::max<int64_t>(0, next - W + 1));
}
namespace {
// DMTP reads W previous rows, DFlash2 includes the anchor in W.
struct ContextHeader {
    uint64_t key;
    int64_t end;
};

constexpr size_t dmtp_stride = dmtp_kv * sizeof(uint16_t);
static_assert(ConversationDraftPage::cells == DmtpContext::page);
static_assert(sizeof(ConversationDraftPage) == 2 * DmtpContext::page * dmtp_stride);

template<class State>
size_t payload_bytes(const State& s, int64_t end) {
    const size_t recent = (size_t) std::min<int64_t>(end, s.dmtp ? W : W - 1);
    if (s.dmtp) {
        const size_t tail = (size_t) (end % DmtpContext::page);
        return sizeof(ContextHeader) + (recent * (taps - 1) + tail) * 2 * dmtp_stride;
    }
    return sizeof(ContextHeader) + recent * s.shape.kv_width() * sizeof(uint16_t) * 2 * taps;
}

template<class Byte>
bool transfer_rows(Byte*& host, uint16_t* base, int64_t at, int64_t rows, size_t stride) {
    const size_t bytes = rows * stride;
    auto* gpu = reinterpret_cast<uint8_t*>(base) + at * stride;
    cudaError_t status;
    if constexpr (std::is_const_v<Byte>) status = cudaMemcpy(gpu, host, bytes, cudaMemcpyHostToDevice);
    else status = cudaMemcpy(host, gpu, bytes, cudaMemcpyDeviceToHost);
    host += bytes;
    return status == cudaSuccess;
}

template<class Conversation, class Byte>
bool transfer_prefix(const Conversation& own, Byte* host, int64_t at, int64_t rows) {
    return transfer_rows(host, own.k.back(), at, rows, dmtp_stride) &&
           transfer_rows(host, own.v.back(), at, rows, dmtp_stride);
}

template<class State, class Conversation, class Checkpoint>
bool transfer_context(State& s, Conversation& own, Checkpoint& c, int64_t end) {
    const int64_t start = std::max<int64_t>(0, end - (s.dmtp ? W : W - 1));
    const size_t stride = s.dmtp ? dmtp_stride : s.shape.kv_width() * sizeof(uint16_t);
    if (cudaStreamSynchronize(own.stream) != cudaSuccess) return false;
    auto* host = [&] {   // a const checkpoint is read into the context, any other one is written from it
        if constexpr (std::is_const_v<Checkpoint>) return c.draft.data();
        else return c.draft.edit();
    }() + sizeof(ContextHeader);
    for (int i = 0; i < taps - (s.dmtp ? 1 : 0); ++i) {
        for (auto* base : {own.k[i], own.v[i]}) {
            for (int64_t at = start; at < end;) {
                const int64_t cell = at % W;
                const int64_t rows = std::min(end - at, W - cell);
                if (!transfer_rows(host, base, cell, rows, stride)) return false;
                at += rows;
            }
        }
    }
    if (s.dmtp) {
        constexpr int64_t page = DmtpContext::page;
        for (int64_t i = 0; i < end / page; ++i) {
            auto& saved = own.saved[i];
            if constexpr (std::is_const_v<Checkpoint>) {
                const auto& p = c.draft_pages[i];
                if (!p || !transfer_prefix(own, p->data.data(), i * page, page)) return false;
                saved = p;
            } else {
                auto p = saved.lock();
                if (!p) {
                    auto data = std::shared_ptr<ConversationDraftPage>(new ConversationDraftPage);
                    if (!transfer_prefix(own, data->data.data(), i * page, page)) return false;
                    saved = p = std::move(data);
                }
                c.draft_pages.push_back(std::move(p));
            }
        }
        const int64_t tail = end % page;
        if (tail && !transfer_prefix(own, host, end - tail, tail)) return false;
    }
    // A nonblocking prompt stream can consume the restored rows immediately.
    if constexpr (std::is_const_v<Checkpoint>) return cudaStreamSynchronize(nullptr) == cudaSuccess;
    return true;
}
}  // namespace

size_t DFlash2::context_bytes(int64_t pos, const std::vector<ConversationCheckpoint>* held, int slot) const {
    if (!state_->cache_context || pos <= 0 || !ready(pos, slot)) return 0;
    const size_t pages = uses_mtp() ? (size_t) (pos / DmtpContext::page) : 0;
    size_t bytes = payload_bytes(*state_, pos) + pages * sizeof(DraftPagePtr);
    for (size_t i = 0; i < pages; ++i) {
        const auto p = state_->at(slot).saved[i].lock();
        if (!p || (held && std::none_of(held->begin(), held->end(), [&](const auto& c) {
                return i < c.draft_pages.size() && c.draft_pages[i] == p;
            }))) bytes += sizeof(ConversationDraftPage);
    }
    return bytes;
}

void DFlash2::save_context(ConversationCheckpoint& checkpoint, int slot) const {
    const auto end = (int64_t) checkpoint.ids.size();
    if (!context_bytes(end, nullptr, slot)) return;
    const ContextHeader h{state_->context_key, end};
    try {
        checkpoint.draft.resize(payload_bytes(*state_, end));
        if (uses_mtp()) checkpoint.draft_pages.reserve((size_t) (end / DmtpContext::page));
        std::memcpy(checkpoint.draft.edit(), &h, sizeof h);
        if (transfer_context(*state_, state_->at(slot), checkpoint, end)) return;
    } catch (const std::bad_alloc&) {}
    checkpoint.draft = {};
    checkpoint.draft_pages.clear();
    log::warn("qwada dflash2", "could not capture draft context");
}

bool DFlash2::restore_context(const ConversationCheckpoint& checkpoint) {
    const auto end = (int64_t) checkpoint.ids.size();
    const auto& bytes = checkpoint.draft;
    auto& s = *state_;
    if (!s.cache_context || !active() || end <= 0 || bytes.size() != payload_bytes(s, end)) return false;
    ContextHeader h;
    std::memcpy(&h, bytes.data(), sizeof h);
    if (h.end != end || h.key != s.context_key) return false;
    auto& own = s.main();
    own.end = -1;
    if (s.dmtp) {
        if (!own.prefix->fits(end) || checkpoint.draft_pages.size() != (size_t) (end / DmtpContext::page)) return false;
        // kv_fit has granted the prefix a budget. Mapping can still fail.
        if (end > own.prefix->cap) s.resize_dmtp(own, end);
        if (!active() || end > own.prefix->cap) return false;
    }
    if (!transfer_context(s, own, checkpoint, end)) {
        log::warn("qwada dflash2", "could not restore draft context");
        return false;
    }
    own.start = s.dmtp ? 0 : std::max<int64_t>(0, end - W + 1);
    own.end = end;
    return true;
}

bool DFlash2::wait(std::string& err) {
    cudaError_t status = cudaSuccess;
    for (const auto& c : state_->conversations)
        if (const cudaError_t e = cudaStreamSynchronize(c.stream); e != cudaSuccess) status = e;
    if (state_->batch.stream)
        if (const cudaError_t e = cudaStreamSynchronize(state_->batch.stream); e != cudaSuccess) status = e;
    if (status == cudaSuccess) return true;
    err = std::string("DFlash2: ") + cudaGetErrorString(status);
    return false;
}

namespace {
int capture_slot(int64_t layer, bool dmtp, bool flash_next) {
    const auto& layers = dmtp ? dmtp_capture_layers : flash_next ? flash_capture_layers : DFlash2::capture_layers;
    const auto it = std::find(layers.begin(), layers.end(), layer);
    return it == layers.end() ? -1 : (int) (it - layers.begin());
}
}

bool DFlash2::tap_prefill(uint16_t* features, int64_t layer, const uint16_t* rows, int count, void* s,
                          std::string& err, const float* residual) {
    const int slot = capture_slot(layer, uses_mtp(), state_->flash_next);
    if (slot < 0 || count == 0) return true;
    if (!features) {
        if (count > window) { err = "DFlash2 feature buffer too small"; return false; }
        features = state_->prefill_features;
    }
    if (state_->flash_next) {
        capture_mean(residual, features, count, slot, (cudaStream_t) s);
        return true;
    }
    const auto status = cudaMemcpy2DAsync(features + slot * H, taps * H * 2,
                                          rows, H * 2, H * 2, count, cudaMemcpyDeviceToDevice, (cudaStream_t) s);
    if (status == cudaSuccess) return true;
    err = std::string("DFlash2 feature capture: ") + cudaGetErrorString(status);
    return false;
}
void DFlash2::tap_verify(int64_t layer, const float* rows, int count, void* s, const float* residual) {
    const int slot = capture_slot(layer, uses_mtp(), state_->flash_next);
    if (slot < 0) return;
    if (state_->flash_next) capture_mean(residual, state_->verify_features, count, slot, (cudaStream_t) s);
    else capture(rows, state_->verify_features, count, slot, (cudaStream_t) s);
}
bool DFlash2::commit_prefill(const uint16_t* features, int64_t pos, int rows, void* s, std::string& err, int slot,
                             int64_t first) {
    if (!features && rows > window) { err = "DFlash2 feature buffer too small"; return false; }
    try {
        state_->append(slot < 0 ? state_->main() : state_->at(slot),
                       (features ? features : state_->prefill_features) + (size_t) first * taps * state_->shape.width, pos, rows,
                       (cudaStream_t) s);
        return true;
    } catch (const std::exception& e) {
        err = std::string("DFlash2 prompt context: ") + e.what();
        return false;
    }
}
bool DFlash2::commit_verify(int64_t pos, int rows, std::string& err) {
    try {
        // DMTP's span starts at the native MTP launch, which records its own start
        if (!state_->dmtp) decode_events().record(DecodeEvents::kDraftPre, state_->main().stream);
        state_->append(state_->main(), state_->verify_features, pos, rows, state_->main().stream);
        return true;
    } catch (const std::exception& e) {
        err = std::string("DFlash2 decode context: ") + e.what();
        return false;
    }
}
bool DFlash2::propose(int32_t anchor, int64_t pos, int count, int32_t* drafts, std::string& err,
                      const float* mtp_hidden, float* conf) {
    try {
        State& s = *state_;
        auto& c = s.main();
        if (count < 1 || count >= block) throw std::runtime_error("DFlash2 draft count out of range");
        if (s.dmtp) {
            if (count == 1) return wait(err);
            if (!mtp_hidden) throw std::runtime_error("DMTP requires the MTP head input");
            c.host_drafts[0] = drafts[0];
            check(cudaMemcpyAsync(s.work.first_head, mtp_hidden, H * sizeof(float), cudaMemcpyDeviceToDevice, c.stream));
        }
        s.launch(c, anchor, pos, count);
        decode_events().record(DecodeEvents::kDraftPost, c.stream);
        if (launch_hook_) {
            auto hook = std::move(launch_hook_);
            launch_hook_ = nullptr;
            hook();
        }
        check(cudaStreamSynchronize(c.stream));
        const int prefix = s.dmtp ? 1 : 0;
        std::copy_n(c.host_drafts, count, drafts);
        if (conf) std::copy_n(c.host_conf + prefix, count - prefix, conf + prefix);
        return true;
    } catch (const std::exception& e) {
        err = std::string("DFlash2 draft: ") + e.what();
        return false;
    }
}

int DFlash2::main_store() const { return (int) state_->conversations.size() - 1; }

void DFlash2::move_store(int from, int to) {
    if (from == to) return;
    auto& src = state_->at(from);
    (void) cudaStreamSynchronize(src.stream);   // the batch works on its own; a failure shows at the next draft
    std::swap(src, state_->at(to));
    src.end = -1;   // what the destination held is not the source's
    src.saved = {};
}

bool DFlash2::copy_store(int from, int to, int64_t cells, std::string& err) {
    if (from == to) return true;
    try {
        State& s = *state_;
        const auto& src = s.at(from);
        auto& dst = s.at(to);
        const size_t stride = (size_t) (s.dmtp ? dmtp_kv : s.shape.kv_width()) * sizeof(uint16_t);
        check(cudaStreamSynchronize(src.stream));
        dst.end = -1;
        dst.tier_recent = src.tier_recent;
        // the head rows go along whether or not the context does: they follow the tokens
        if (s.n_rows) {
            check(cudaStreamSynchronize(dst.stream));
            dst.noted = src.noted;
            std::copy_n(src.host_context, src.context_used, dst.host_context);
            check(cudaMemsetAsync(dst.draft_rows + s.n_base, 0xff, context_rows * sizeof(int32_t), dst.stream));
            dst.context_used = src.context_used;
            dst.context_flushed = 0;
            s.flush_context(dst, dst.stream);
        }
        check(cudaStreamSynchronize(dst.stream));
        if (src.end != cells) return true;   // no context for these tokens: the next request reads its own
        auto copy = [&](uint16_t* to_rows, const uint16_t* from_rows, int64_t rows) {
            check(cudaMemcpyAsync(to_rows, from_rows, (size_t) rows * stride, cudaMemcpyDeviceToDevice, dst.stream));
        };
        if (s.dmtp) {
            auto& prefix = *dst.prefix;
            prefix.active = src.prefix->active && prefix.fits(cells);
            if (prefix.active && cells > prefix.cap) s.resize_dmtp(dst, cells);
            if (!prefix.active) return true;
            copy(dst.k.back(), src.k.back(), cells);
            copy(dst.v.back(), src.v.back(), cells);
            dst.saved = src.saved;
        }
        const int64_t rows = std::min<int64_t>(cells, W);   // the ring's used part
        for (int i = 0; i < taps - (s.dmtp ? 1 : 0); ++i) {
            copy(dst.k[i], src.k[i], rows);
            copy(dst.v[i], src.v[i], rows);
        }
        check(cudaStreamSynchronize(dst.stream));
        dst.start = src.start;
        dst.end = src.end;
        return true;
    } catch (const std::exception& e) {
        err = std::string("DFlash2 context copy: ") + e.what();
        return false;
    }
}

}  // namespace qwada::core
