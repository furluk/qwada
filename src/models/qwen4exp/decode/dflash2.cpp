#include "dflash2_state.hpp"

#include "qwada/log.hpp"
#include "qwada/ggml/ggml.h"
#include "qwada/kernels/elementwise.hpp"
#include "qwada/kernels/native_mmvq.hpp"
#include "qwada/kernels/sampler.hpp"
#include "qwada/models/qwen4exp/kernels/q80_vhead.hpp"
#include "qwada/models/qwen4exp/kernels/q6k_head.hpp"
#include "qwada/models/qwen4exp/kernels/fused_gr.hpp"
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
    for (void* ptr : allocations) cudaFree(ptr);
    for (void* ptr : pinned) cudaFreeHost(ptr);
    for (auto& c : conversations) {
        if (c.stream) cudaStreamDestroy(c.stream);
        if (c.head_ready) cudaEventDestroy(c.head_ready);
    }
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
    prefill_features = slots == 0 ? reinterpret_cast<uint16_t*>(main().work.attn_partial)
                                  : allocate<uint16_t>((size_t) W * h * taps);
    verify_features = allocate<uint16_t>((size_t) (slots == 0 ? B : kernels::kBatchMaxT) * h * taps);
    // The context projection consumes the captured features before the layer projections need their scratch.
    static_assert(2 * flash.kv_width() <= flash.width && 2 * kv <= H);
    prompt.kv = dmtp ? allocate<uint16_t>(W * 2 * dmtp_kv) : prefill_features;
    prompt.hidden = allocate<uint16_t>((size_t) W * h);
    if (slots == 0) return;
    for (auto& c : conversations) {
        // one projection writes every layer's rows
        c.window.kv = allocate<uint16_t>((size_t) taps * B * 2 * (dmtp ? dmtp_kv : shape.kv_width()));
        c.window.hidden = allocate<uint16_t>(B * h);
    }
}

void DFlash2::State::init_conversation(Conversation& c, bool holds_taps) {
    check(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking));
    check(cudaEventCreateWithFlags(&c.head_ready, cudaEventDisableTiming));
    const size_t cells = (size_t) W * (dmtp ? dmtp_kv : shape.kv_width());
    for (int i = 0; i < taps - (dmtp ? 1 : 0); ++i) {
        c.k[i] = allocate<uint16_t>(cells);
        c.v[i] = allocate<uint16_t>(cells);
    }
    if (dmtp && c.prefix->arena.valid()) {
        c.k.back() = reinterpret_cast<uint16_t*>(c.prefix->arena.array(0));
        c.v.back() = reinterpret_cast<uint16_t*>(c.prefix->arena.array(1));
        c.work.attn_partial = reinterpret_cast<float*>(c.prefix->arena.array(2));
    } else {
        if (dmtp) {
            const size_t all = (size_t) c.prefix->cap * dmtp_kv;
            c.k.back() = allocate<uint16_t>(all);
            c.v.back() = allocate<uint16_t>(all);
        }
        const size_t elems = dmtp ? attention_workspace(dmtp_dim, std::max(c.prefix->cap, W))
                                  : attention_workspace(dim, W) * shape.queries / heads;
        c.work.attn_partial = allocate<float>(holds_taps ? std::max(elems, (size_t) W * shape.width * taps / 2) : elems);
    }
    init_work(c.work);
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

void DFlash2::State::init_work(Work& w) {
    const int h = shape.width;
    const int q_width = dmtp ? dmtp_q : shape.q_width();
    const int kv_width = dmtp ? dmtp_kv : shape.kv_width();
    w.residual = allocate<uint16_t>(B * h);
    w.normalized = allocate<uint16_t>(B * h);
    w.convolved = allocate<uint16_t>(B * h);
    w.delta = allocate<uint16_t>(B * shape.coeffs());
    w.qkv_rows = allocate<uint16_t>(B * (q_width + 2 * kv_width));
    w.q = allocate<uint16_t>(B * q_width);
    w.k = allocate<uint16_t>(B * kv_width);
    w.v = allocate<uint16_t>(B * kv_width);
    w.attn = allocate<uint16_t>(B * q_width);
    w.out = allocate<uint16_t>(B * h);
    w.gate_up = allocate<uint16_t>(B * 2 * shape.intermediate);
    w.selector_rows = allocate<uint16_t>((B - 1) * rank);
    w.x_f32 = allocate<float>(B * h);
    if (!q4_ffn) w.activated = allocate<uint16_t>(B * shape.intermediate);
    w.logits = allocate<float>((B - 1) * vocab);
    w.x_q8 = allocate<uint8_t>(kernels::native_q8_1_bytes(q4_projections ? taps * h : shape.intermediate, B));
    w.candidate_ids = allocate<int32_t>((B - 1) * top_k);
    w.candidate_scratch = allocate<uint8_t>(kernels::top_logit_scratch_bytes(B - 1, vocab));
    w.candidate_counters = allocate<unsigned>(B - 1);
    check(cudaMemset(w.candidate_counters, 0, (B - 1) * sizeof(unsigned)));
    w.selected = allocate<int32_t>(B - 1);
    w.selected_conf = allocate<float>(B - 1);
    if (dmtp) {
        w.stack = allocate<float>(B * hc * H);
        w.mix = allocate<float>(B * H);
        w.block_out = allocate<float>(B * H);
        w.inj = allocate<float>(2 * B * hc);
        w.lo = allocate<float>(B * rank);
        w.rs = allocate<float>(B * hc);
        w.xn = allocate<float>(B * hc * H);
        w.first_head = allocate<float>(H);
        w.gate = allocate<uint16_t>(B * dmtp_q);
        w.condition = allocate<uint16_t>(H);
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
    auto& w = c.work;
    const auto& out = &c == &main() ? prompt : c.window;
    if (dmtp) {
        auto& prefix = *c.prefix;
        if (!prefix.active) return;
        if ((pos != 0 && pos != c.end) || !prefix.fits(pos + rows)) {
            prefix.active = false;
            c.end = -1;
            resize_dmtp(c, 0);
            return;
        }
        if (pos + rows > prefix.cap) {
            resize_dmtp(c, pos + rows);
            if (!prefix.active) return;
        }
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
            const auto project_rows = n > B ? kernels::native_q4_k_prompt_bf16 : kernels::native_q4_k_mmvq_bf16;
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
                    if (q4_projections) kernels::native_q4_k_mmvq_bf16(weight, w.x_q8, out.kv, h, 2 * keys, n, s);
                    else project(out.hidden + r * h, weight, out.kv, n, 2 * keys, h, w.x_q8, s);
                    store_kv(out.kv, l.k_norm, c.k[i], c.v[i], n, pos + r, flash_next, s);
                }
            }
        }
    }
    check(cudaGetLastError());
    if (c.end != pos) c.start = pos;
    c.end = pos + rows;
    if (!dmtp) c.start = std::max(c.start, c.end - W);
}

void DFlash2::State::stage_params(Conversation& c, int32_t anchor, int64_t pos) {
    std::array<int32_t, B> ids;
    ids.fill(mask);
    ids[0] = anchor;
    if (dmtp) {
        ids[1] = c.host_drafts[0];
        for (int i = 2; i < B; ++i) ids[i] = dmtp_mask + i - 1;
    }
    std::copy(ids.begin(), ids.end(), c.host_ids);
    *c.host_pos = pos;
    *c.host_anchor = anchor;
}

namespace {
template<class Conversation>
void copy_params(const Conversation& c, cudaStream_t s) {
    check(cudaMemcpyAsync(c.pos_dev, c.host_pos, sizeof(int64_t), cudaMemcpyHostToDevice, s));
    check(cudaMemcpyAsync(c.anchor_dev, c.host_anchor, sizeof(int32_t), cudaMemcpyHostToDevice, s));
    check(cudaMemcpyAsync(c.block_ids, c.host_ids, B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
}
}

void DFlash2::State::record_block_forward(Conversation& c, int count) {
    auto& w = c.work;
    const auto stream = c.stream;
    if (dmtp) {
        record_dmtp(c, count);
        return;
    }
    // Flash-Next has non-causal draft attention, so all mask rows must participate.
    const int rows = flash_next ? B : count + 1;
    const int h = shape.width, width = shape.intermediate, queries = shape.q_width();
    native_embed()->gather_dev(c.block_ids, rows, w.x_f32, stream);
    kernels::f32_to_bf16_bulk(w.x_f32, w.residual, rows * h, stream);
    for (int i = 0; i < taps; ++i) {
        const auto& layer = layers[i];
        auto apply_conv = [&](const Conv& weights, const uint16_t* input_norm) {
            norm(w.residual, input_norm, w.normalized, rows, stream, false, h);
            project(w.normalized, weights.projection, w.delta, rows, shape.coeffs(), h, w.x_q8, stream);
            conv(w.normalized, w.delta, weights.base, w.convolved, rows, false, nullptr, stream, h);
        };
        apply_conv(layer.attn_conv, layer.input_norm);
        project(w.convolved, layer.qkv, w.qkv_rows, rows, queries + 2 * shape.kv_width(), h, w.x_q8, stream);
        qkv_dev(w.qkv_rows, layer.q_norm, layer.k_norm, w.q, w.k, w.v, rows, c.pos_dev, stream, flash_next);
        attention_mma(w.q, w.k, w.v, c.k[i], c.v[i], rows, dim, c.pos_dev, W, false, w.attn_partial, w.attn, stream, flash_next);
        project(w.attn, layer.out, w.out, rows, h, queries, w.x_q8, stream);
        conv(w.out, w.delta, layer.attn_conv.base, nullptr, rows, true, w.residual, stream, h);

        apply_conv(layer.mlp_conv, layer.post_attn_norm);
        if (q4_ffn) {
            project_q4_k(static_cast<const uint8_t*>(layer.gate_up), w.convolved, w.gate_up, rows, 2 * width, h, w.x_q8, stream);
            kernels::native_swiglu_quantize_q8_1_bf16(w.gate_up, w.x_q8, width, rows, stream);
            kernels::native_q4_k_mmvq_bf16(layer.down, w.x_q8, w.out, width, h, rows, stream);
        } else {
            project(w.convolved, layer.gate_up, w.gate_up, rows, 2 * width, h, w.x_q8, stream);
            swiglu(w.gate_up, w.activated, rows, width, stream);
            project(w.activated, layer.down, w.out, rows, h, width, w.x_q8, stream);
        }
        conv(w.out, w.delta, layer.mlp_conv.base, nullptr, rows, true, w.residual, stream, h);
    }
    norm(w.residual + h, final_norm, w.normalized, count, stream, false, h);
    record_selector(c, w.normalized, c.anchor_dev, count);
}

void DFlash2::State::record_selector(Conversation& c, const uint16_t* states, const int32_t* first_id, int count) {
    auto& w = c.work;
    const auto stream = c.stream;
    const int h = shape.width;
    kernels::native_quantize_q8_1_bf16(states, w.x_q8, h, count, stream);
    const int n = c.draft_rows ? (c.tier ? n_rows : n_base + context_rows) : vocab;
    if (c.draft_rows && ((h == 2048 && (count == 6 || count == 7)) || (h == 2560 && count == 7)))
        kernels::q6k_draft_head(head->weights(), c.draft_rows, w.x_q8, w.logits, h, n, count, stream);
    else if (c.draft_rows) kernels::native_q6_k_mmvq_rows_multi(head->weights(), c.draft_rows, w.x_q8, w.logits, h, n, count, stream);
    else if (head->planes()) kernels::q80p_mmvq(head->weights(), w.x_q8, w.logits, h, vocab, count, stream);
    else kernels::native_mmvq(head->type(), head->weights(), w.x_q8, w.logits, h, vocab, count, stream);
    kernels::top_logit_ids(w.logits, count, n, top_k, w.candidate_ids, w.candidate_scratch, w.candidate_counters, stream);
    dflash2::project(selector, states, w.selector_rows, count, rank, h, stream);
    select_dev(w.logits, w.candidate_ids, w.selector_rows, predecessor, successor, first_id, count, w.selected, w.selected_conf,
               stream, c.draft_rows, n, q4_codebooks);
    check(cudaGetLastError());
}

void DFlash2::State::record_dmtp(Conversation& c, int count) {
    auto& w = c.work;
    const auto stream = c.stream;
    // The draft always attends to all eight query rows, even when fewer proposals are scored.
    using kernels::FusedGrArgs;
    auto read = [&](const Hc& mix, const float* previous_injection, float* inject, int rows) {
        std::array<FusedGrArgs, B> args{};
        for (int r = 0; r < rows; ++r) {
            auto& a = args[r];
            a.R = a.R_out = w.stack + r * hc * H;
            a.apply = previous_injection != nullptr;
            a.bo_prev = w.block_out + r * H;
            if (a.apply) a.inj_prev = previous_injection + r * hc;
            a.w_norm = mix.norm; a.w_down = mix.down; a.w_up = mix.up; a.w_inject = mix.inject;
            a.lo = w.lo + r * rank; a.rs = w.rs + r * hc;
            a.inject_out = inject + r * hc;
            a.mixed = w.mix + r * H;
        }
        kernels::fused_gr_read_multi(args.data(), rows, w.xn, stream);
        kernels::f32_to_bf16_bulk(w.mix, w.normalized, rows * H, stream);
    };
    auto q4 = [&](const uint8_t* weight, const uint16_t* x, uint16_t* y, int n, int in) {
        project_q4_k(weight, x, y, B, n, in, w.x_q8, stream);
    };
    native_embed()->gather_dev(c.block_ids, B, w.x_f32, stream);
    kernels::f32_to_bf16_bulk(w.x_f32, w.residual, B * H, stream);
    kernels::f32_to_bf16_bulk(w.first_head, w.condition, H, stream);
    norm(w.condition, dmtp->condition_norm, w.condition, 1, stream);
    // The conditioner stays BF16 even when the block projections use Q4_K.
    dflash2::project(dmtp->condition_down, w.condition, w.gate, 1, rank, H, stream);
    dflash2::project(dmtp->condition_up, w.gate, w.condition, 1, H, rank, stream);
    dmtp_condition_stack(w.residual, w.condition, w.stack, stream);
    float* const attn_inj = w.inj;
    float* const mlp_inj = w.inj + B * hc;
    for (int i = 0; i < taps; ++i) {
        const auto& layer = layers[i];
        const auto& dl = dmtp->layers[i];
        read(dl.attn_hc, i > 0 ? mlp_inj : nullptr, attn_inj, B);
        q4(dl.attn_conv, w.normalized, w.delta, conv_coeffs, H);
        conv(w.normalized, w.delta, layer.attn_conv.base, w.convolved, B, false, nullptr, stream);
        kernels::native_quantize_q8_1_bf16(w.convolved, w.x_q8, H, B, stream);
        kernels::native_q4_k_mmvq_bf16(dl.qkv, w.x_q8, w.qkv_rows, H, dmtp_q + 2 * dmtp_kv, B, stream);
        dmtp_qkv(w.qkv_rows, layer.q_norm, layer.k_norm, w.q, w.k, w.v, c.pos_dev, stream);
        attention_mma(w.q, w.k, w.v, c.k[i], c.v[i], B, dmtp_dim, c.pos_dev, c.prefix->cap,
                       i == taps - 1, w.attn_partial, w.attn, stream);
        kernels::native_q4_k_mmvq_bf16(dl.gate, w.x_q8, w.gate, H, dmtp_q, B, stream);
        dmtp_gate(w.attn, w.gate, stream);
        q4(dl.out, w.attn, w.out, H, dmtp_q);
        conv_post_f32(w.out, w.delta, layer.attn_conv.base, w.block_out, B, 0, stream);

        read(dl.mlp_hc, attn_inj, mlp_inj, B);
        q4(dl.mlp_conv, w.normalized, w.delta, conv_coeffs, H);
        conv(w.normalized, w.delta, layer.mlp_conv.base, w.convolved, B, false, nullptr, stream);
        q4(static_cast<const uint8_t*>(layer.gate_up), w.convolved, w.gate_up, 2 * dmtp_ff, H);
        kernels::native_swiglu_quantize_q8_1_bf16(w.gate_up, w.x_q8, dmtp_ff, B, stream);
        kernels::native_q4_k_mmvq_bf16(layer.down, w.x_q8, w.out, dmtp_ff, H, B, stream);
        conv_post_f32(w.out, w.delta, layer.mlp_conv.base, w.block_out, B, 1000.0f, stream);
    }
    read(dmtp->final_hc, mlp_inj, attn_inj, count);
    record_selector(c, w.normalized + H, c.block_ids + 1, count - 1);
}

void DFlash2::State::capture(Conversation& c, int count) {
    const auto stream = c.stream;
    auto& exec = c.graphs[c.tier][count];
    if (exec) return;
    copy_params(c, stream);
    record_block_forward(c, count);   // warm up the first launch before capture
    check(cudaStreamSynchronize(stream));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    copy_params(c, stream);
    record_block_forward(c, count);
    const int prefix = dmtp ? 1 : 0;
    check(cudaMemcpyAsync(c.host_drafts + prefix, c.work.selected, (size_t) (count - prefix) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(c.host_conf + prefix, c.work.selected_conf, (size_t) (count - prefix) * sizeof(float),
                          cudaMemcpyDeviceToHost, stream));
    cudaGraph_t graph = nullptr;
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphDestroy(graph));
    check(cudaGraphUpload(exec, stream));
    check(cudaStreamSynchronize(stream));
}

// The draft graph for `count` drafts after `anchor` at `pos`; with DMTP host_drafts[0] is the caller's first draft.
void DFlash2::State::launch(Conversation& c, int32_t anchor, int64_t pos, int count) {
    if (n_rows) {
        auto added = [&](int32_t token) { return token >= 0 && token < vocab && kind[(size_t) token] == kAdded; };
        if (added(anchor) || (dmtp && added(c.host_drafts[0]))) c.tier_recent = 32;
        c.tier = c.tier_recent > 0 ? 1 : 0;
        if (c.tier_recent > 0) --c.tier_recent;
        note(c, anchor);
        if (dmtp) note(c, c.host_drafts[0]);
        flush_context(c);
    }
    stage_params(c, anchor, pos);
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
void DFlash2::State::flush_context(Conversation& c) {
    if (c.context_flushed == c.context_used) return;
    check(cudaMemcpyAsync(c.draft_rows + n_base + c.context_flushed, c.host_context + c.context_flushed,
                          (size_t) (c.context_used - c.context_flushed) * sizeof(int32_t), cudaMemcpyHostToDevice, c.stream));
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
    auto* host = c.draft.data() + sizeof(ContextHeader);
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
        std::memcpy(checkpoint.draft.data(), &h, sizeof h);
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
bool DFlash2::commit_prefill(const uint16_t* features, int64_t pos, int rows, void* s, std::string& err) {
    if (!features && rows > window) { err = "DFlash2 feature buffer too small"; return false; }
    try {
        state_->append(state_->main(), features ? features : state_->prefill_features, pos, rows,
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
            check(cudaMemcpyAsync(c.work.first_head, mtp_hidden, H * sizeof(float), cudaMemcpyDeviceToDevice, c.stream));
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
            s.flush_context(dst);
        }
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

bool DFlash2::commit_slot(int slot, int row, int64_t pos, int rows, std::string& err) {
    try {
        State& s = *state_;
        auto& c = s.at(slot);
        s.append(c, s.verify_features + (size_t) row * taps * s.shape.width, pos, rows, c.stream);
        return true;
    } catch (const std::exception& e) {
        err = std::string("DFlash2 slot context: ") + e.what();
        return false;
    }
}

bool DFlash2::launch_slot(const SlotDraft& d, std::string& err) {
    try {
        State& s = *state_;
        auto& c = s.at(d.slot);
        if (d.count < 1 || d.count >= block) throw std::runtime_error("draft count out of range");
        if (s.dmtp) {
            if (!d.mtp_hidden) throw std::runtime_error("DMTP requires the MTP head input");
            c.host_drafts[0] = d.drafts[0];
            // On its producer's stream: the next slot's MTP step overwrites it.
            const auto producer = (cudaStream_t) d.mtp_stream;
            check(cudaMemcpyAsync(c.work.first_head, d.mtp_hidden, H * sizeof(float), cudaMemcpyDeviceToDevice, producer));
            check(cudaEventRecord(c.head_ready, producer));
            check(cudaStreamWaitEvent(c.stream, c.head_ready, 0));
        }
        s.launch(c, d.anchor, d.pos, d.count);
        return true;
    } catch (const std::exception& e) {
        err = std::string("DFlash2 slot draft: ") + e.what();
        return false;
    }
}

bool DFlash2::collect_slots(const SlotDraft* drafts, int n, std::string& err) {
    try {
        const int prefix = state_->dmtp ? 1 : 0;
        for (int i = 0; i < n; ++i) {
            const auto& d = drafts[i];
            const auto& c = state_->at(d.slot);
            check(cudaStreamSynchronize(c.stream));
            std::copy_n(c.host_drafts + prefix, d.count - prefix, d.drafts + prefix);
            std::copy_n(c.host_conf + prefix, d.count - prefix, d.conf + prefix);
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("DFlash2 slot drafts: ") + e.what();
        return false;
    }
}
}  // namespace qwada::core
