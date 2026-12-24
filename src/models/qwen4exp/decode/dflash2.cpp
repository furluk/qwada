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
    if (stream) cudaStreamSynchronize(stream);
    discard_graphs();
    for (void* ptr : allocations) cudaFree(ptr);
    for (void* ptr : pinned) cudaFreeHost(ptr);
    if (stream) cudaStreamDestroy(stream);
}

void DFlash2::State::discard_graphs() {
    for (auto& tier_graphs : graphs)
        for (auto& graph : tier_graphs) if (graph) {
            cudaGraphExecDestroy(graph);
            graph = nullptr;
        }
}

void DFlash2::State::resize_dmtp(int64_t cells) {
    auto& prefix = dmtp->prefix;
    const int previous = prefix.cap;
    std::string err;
    if (!prefix.resize(cells, err)) {
        log::warn("qwada dflash2", "DMTP using native MTP: %s", err.c_str());
        prefix.active = false;
        end = -1;
    }
    if (previous == prefix.cap) return;
    // The captured full-attention grid and partial strides depend on the backed prefix.
    discard_graphs();
    log::info("qwada dflash2", "DMTP mapped %d cells, %llu MiB", prefix.cap,
              (unsigned long long) (prefix.arena.mapped_bytes() >> 20));
}

void DFlash2::State::init(const NativeHead& native) {
    if (!native.loaded() || native_embed() == nullptr)
        throw std::runtime_error("the target must provide its native token embedding and output head");
    const int h = shape.width;
    head = &native;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (dmtp && dmtp->prefix.arena.valid()) {
        auto& prefix = dmtp->prefix;
        layers.back().context_k = reinterpret_cast<uint16_t*>(prefix.arena.array(0));
        layers.back().context_v = reinterpret_cast<uint16_t*>(prefix.arena.array(1));
        attn_partial = reinterpret_cast<float*>(prefix.arena.array(2));
        log::info("qwada dflash2", "DMTP mapped %d cells, %llu MiB", prefix.cap,
                  (unsigned long long) (prefix.arena.mapped_bytes() >> 20));
    } else {
        if (dmtp) {
            const size_t cells = (size_t) dmtp->prefix.cap * dmtp_kv;
            layers.back().context_k = allocate<uint16_t>(cells);
            layers.back().context_v = allocate<uint16_t>(cells);
        }
        const size_t elems = dmtp ? attention_workspace(dmtp_dim, std::max(dmtp->prefix.cap, W))
                                  : attention_workspace(dim, W) * shape.queries / heads;
        attn_partial = allocate<float>(std::max(elems, (size_t) W * h * taps / 2));
    }
    prefill_features = reinterpret_cast<uint16_t*>(attn_partial);
    verify_features = allocate<uint16_t>(B * h * taps);
    context = allocate<uint16_t>(W * h);
    // The context projection consumes the captured features before the layer projections need their scratch.
    static_assert(2 * flash.kv_width() <= flash.width && 2 * kv <= H);
    context_kv = dmtp ? allocate<uint16_t>(W * 2 * dmtp_kv) : prefill_features;
    residual = allocate<uint16_t>(B * h);
    normalized = allocate<uint16_t>(B * h);
    convolved = allocate<uint16_t>(B * h);
    delta = allocate<uint16_t>(B * shape.coeffs());
    const int q_width = dmtp ? dmtp_q : shape.q_width();
    const int kv_width = dmtp ? dmtp_kv : shape.kv_width();
    qkv_rows = allocate<uint16_t>(B * (q_width + 2 * kv_width));
    q = allocate<uint16_t>(B * q_width);
    k = allocate<uint16_t>(B * kv_width);
    v = allocate<uint16_t>(B * kv_width);
    attn = allocate<uint16_t>(B * q_width);
    out = allocate<uint16_t>(B * h);
    gate_up = allocate<uint16_t>(B * 2 * shape.intermediate);
    selector_rows = allocate<uint16_t>((B - 1) * rank);
    x_f32 = allocate<float>(B * h);
    if (!q4_ffn) activated = allocate<uint16_t>(B * shape.intermediate);
    if (dmtp) {
        dmtp->stack = allocate<float>(B * hc * H);
        dmtp->mix = allocate<float>(B * H);
        dmtp->block_out = allocate<float>(B * H);
        dmtp->inj = allocate<float>(2 * B * hc);
        dmtp->lo = allocate<float>(B * rank);
        dmtp->rs = allocate<float>(B * hc);
        dmtp->xn = allocate<float>(B * hc * H);
        dmtp->first_head = allocate<float>(H);
        dmtp->gate = allocate<uint16_t>(B * dmtp_q);
        dmtp->condition = allocate<uint16_t>(H);
    }
    logits = allocate<float>((B - 1) * vocab);
    x_q8 = allocate<uint8_t>(kernels::native_q8_1_bytes(q4_projections ? taps * h : shape.intermediate, B));
    block_ids = allocate<int32_t>(B);
    candidate_ids = allocate<int32_t>((B - 1) * top_k);
    candidate_scratch = allocate<uint8_t>(kernels::top_logit_scratch_bytes(B - 1, vocab));
    candidate_counters = allocate<unsigned>(B - 1);
    check(cudaMemsetAsync(candidate_counters, 0, (B - 1) * sizeof(unsigned), stream));
    selected = allocate<int32_t>(B - 1);
    selected_conf = allocate<float>(B - 1);
    pos_dev = allocate<int64_t>(1);
    anchor_dev = allocate<int32_t>(1);
    host_pos = allocate_host<int64_t>(1);
    host_anchor = allocate_host<int32_t>(1);
    host_ids = allocate_host<int32_t>(B);
    host_drafts = allocate_host<int32_t>(B - 1);
    host_conf = allocate_host<float>(B - 1);
}

void DFlash2::State::project(const uint16_t* x, const void* w, uint16_t* y, int rows, int n, int in,
                             cudaStream_t s) {
    if (!q4_projections) {
        dflash2::project(static_cast<const uint16_t*>(w), x, y, rows, n, in, s);
        return;
    }
    // The MMVQ scratch holds a single verification block, even for a long prompt.
    for (int r = 0; r < rows; r += B)
        project_q4_k(static_cast<const uint8_t*>(w), x + r * in, y + r * n, std::min(B, rows - r), n, in, x_q8, s);
}

void DFlash2::State::append(const uint16_t* features, int64_t pos, int rows, cudaStream_t s) {
    if (rows == 0) return;
    if (dmtp) {
        if (!dmtp->prefix.active) return;
        if ((pos != 0 && pos != end) || !dmtp->prefix.fits(pos + rows)) {
            dmtp->prefix.active = false;
            end = -1;
            resize_dmtp(0);
            return;
        }
        if (pos + rows > dmtp->prefix.cap) {
            resize_dmtp(pos + rows);
            if (!dmtp->prefix.active) return;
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
            auto* packed = n > B ? reinterpret_cast<uint8_t*>(context_kv + batch * 2 * dmtp_kv) : x_q8;
            const auto project_rows = n > B ? kernels::native_q4_k_prompt_bf16 : kernels::native_q4_k_mmvq_bf16;
            kernels::native_quantize_q8_1_bf16(features + (size_t) r * taps * H, packed, n * taps * H, 1, s);
            project_rows(dmtp->fc, packed, context, taps * H, H, n, s);
            norm(context, hidden_norm, context, n, s, true);
            kernels::native_quantize_q8_1_bf16(context, packed, n * H, 1, s);
            for (int i = prefix_only ? taps - 1 : 0; i < taps; ++i) {
                const auto& layer = layers[i];
                project_rows(dmtp->layers[i].kv, packed, context_kv, H, 2 * dmtp_kv, n, s);
                dmtp_context_kv(context_kv, layer.k_norm, layer.context_k, layer.context_v, n,
                                 pos + r, i == taps - 1 ? dmtp->prefix.cap : W, s);
            }
            r += n;
        }
    } else {
        const int h = shape.width, keys = shape.kv_width();
        project(features, fc, context, rows, h, taps * h, s);
        norm(context, hidden_norm, context, rows, s, false, h);
        if (!flash_next && !q4_projections) {
            ContextLayers batch;
            for (int i = 0; i < taps; ++i) {
                const auto& l = layers[i];
                batch.layer[i] = {static_cast<const uint16_t*>(l.qkv) + H * H, l.k_norm, l.context_k, l.context_v};
            }
            append_context(batch, context, context_kv, rows, pos, s);
        } else {
            // Reuse each block of quantized activations across all five K/V projections.
            const size_t offset = shape.q_width() * (q4_projections ? ggml_row_size(GGML_TYPE_Q4_K, h) : h * sizeof(uint16_t));
            for (int r = 0; r < rows; r += B) {
                const int n = std::min(B, rows - r);
                if (q4_projections) kernels::native_quantize_q8_1_bf16(context + r * h, x_q8, h, n, s);
                for (const auto& l : layers) {
                    const auto* w = static_cast<const uint8_t*>(l.qkv) + offset;
                    if (q4_projections) kernels::native_q4_k_mmvq_bf16(w, x_q8, context_kv, h, 2 * keys, n, s);
                    else project(context + r * h, w, context_kv, n, 2 * keys, h, s);
                    store_kv(context_kv, l.k_norm, l.context_k, l.context_v, n, pos + r, flash_next, s);
                }
            }
        }
    }
    check(cudaGetLastError());
    if (end != pos) start = pos;
    end = pos + rows;
    if (!dmtp) start = std::max(start, end - W);
}

void DFlash2::State::stage_params(int32_t anchor, int64_t pos) {
    std::array<int32_t, B> ids;
    ids.fill(mask);
    ids[0] = anchor;
    if (dmtp) {
        ids[1] = host_drafts[0];
        for (int i = 2; i < B; ++i) ids[i] = dmtp_mask + i - 1;
    }
    std::copy(ids.begin(), ids.end(), host_ids);
    *host_pos = pos;
    *host_anchor = anchor;
}

namespace {
void copy_params(int64_t* pos_dev, int32_t* anchor_dev, int32_t* block_ids,
                 const int64_t* host_pos, const int32_t* host_anchor, const int32_t* host_ids, cudaStream_t s) {
    check(cudaMemcpyAsync(pos_dev, host_pos, sizeof(int64_t), cudaMemcpyHostToDevice, s));
    check(cudaMemcpyAsync(anchor_dev, host_anchor, sizeof(int32_t), cudaMemcpyHostToDevice, s));
    check(cudaMemcpyAsync(block_ids, host_ids, B * sizeof(int32_t), cudaMemcpyHostToDevice, s));
}
}

void DFlash2::State::record_block_forward(int count) {
    if (dmtp) {
        record_dmtp(count);
        return;
    }
    // Flash-Next has non-causal draft attention, so all mask rows must participate.
    const int rows = flash_next ? B : count + 1;
    const int h = shape.width, width = shape.intermediate, queries = shape.q_width();
    native_embed()->gather_dev(block_ids, rows, x_f32, stream);
    kernels::f32_to_bf16_bulk(x_f32, residual, rows * h, stream);
    for (const auto& layer : layers) {
        auto apply_conv = [&](const Conv& weights, const uint16_t* input_norm) {
            norm(residual, input_norm, normalized, rows, stream, false, h);
            project(normalized, weights.projection, delta, rows, shape.coeffs(), h, stream);
            conv(normalized, delta, weights.base, convolved, rows, false, nullptr, stream, h);
        };
        apply_conv(layer.attn_conv, layer.input_norm);
        project(convolved, layer.qkv, qkv_rows, rows, queries + 2 * shape.kv_width(), h, stream);
        qkv_dev(qkv_rows, layer.q_norm, layer.k_norm, q, k, v, rows, pos_dev, stream, flash_next);
        attention_mma(q, k, v, layer.context_k, layer.context_v, rows, dim, pos_dev, W, false, attn_partial, attn, stream, flash_next);
        project(attn, layer.out, out, rows, h, queries, stream);
        conv(out, delta, layer.attn_conv.base, nullptr, rows, true, residual, stream, h);

        apply_conv(layer.mlp_conv, layer.post_attn_norm);
        if (q4_ffn) {
            project_q4_k(static_cast<const uint8_t*>(layer.gate_up), convolved, gate_up, rows, 2 * width, h, x_q8, stream);
            kernels::native_swiglu_quantize_q8_1_bf16(gate_up, x_q8, width, rows, stream);
            kernels::native_q4_k_mmvq_bf16(layer.down, x_q8, out, width, h, rows, stream);
        } else {
            project(convolved, layer.gate_up, gate_up, rows, 2 * width, h, stream);
            swiglu(gate_up, activated, rows, width, stream);
            project(activated, layer.down, out, rows, h, width, stream);
        }
        conv(out, delta, layer.mlp_conv.base, nullptr, rows, true, residual, stream, h);
    }
    norm(residual + h, final_norm, normalized, count, stream, false, h);
    record_selector(normalized, anchor_dev, count);
}

void DFlash2::State::record_selector(const uint16_t* states, const int32_t* first_id, int count) {
    const int h = shape.width;
    kernels::native_quantize_q8_1_bf16(states, x_q8, h, count, stream);
    const int n = draft_rows ? (tier ? n_rows : n_base + context_rows) : vocab;
    if (draft_rows && ((h == 2048 && (count == 6 || count == 7)) || (h == 2560 && count == 7)))
        kernels::q6k_draft_head(head->weights(), draft_rows, x_q8, logits, h, n, count, stream);
    else if (draft_rows) kernels::native_q6_k_mmvq_rows_multi(head->weights(), draft_rows, x_q8, logits, h, n, count, stream);
    else if (head->planes()) kernels::q80p_mmvq(head->weights(), x_q8, logits, h, vocab, count, stream);
    else kernels::native_mmvq(head->type(), head->weights(), x_q8, logits, h, vocab, count, stream);
    kernels::top_logit_ids(logits, count, n, top_k, candidate_ids, candidate_scratch, candidate_counters, stream);
    dflash2::project(selector, states, selector_rows, count, rank, h, stream);
    select_dev(logits, candidate_ids, selector_rows, predecessor, successor, first_id, count, selected, selected_conf,
               stream, draft_rows, n, q4_codebooks);
    check(cudaGetLastError());
}

void DFlash2::State::record_dmtp(int count) {
    // The draft always attends to all eight query rows, even when fewer proposals are scored.
    using kernels::FusedGrArgs;
    auto read = [&](const Hc& w, const float* previous_injection, float* inject, int rows) {
        std::array<FusedGrArgs, B> args{};
        for (int r = 0; r < rows; ++r) {
            auto& a = args[r];
            a.R = a.R_out = dmtp->stack + r * hc * H;
            a.apply = previous_injection != nullptr;
            a.bo_prev = dmtp->block_out + r * H;
            if (a.apply) a.inj_prev = previous_injection + r * hc;
            a.w_norm = w.norm; a.w_down = w.down; a.w_up = w.up; a.w_inject = w.inject;
            a.lo = dmtp->lo + r * rank; a.rs = dmtp->rs + r * hc;
            a.inject_out = inject + r * hc;
            a.mixed = dmtp->mix + r * H;
        }
        kernels::fused_gr_read_multi(args.data(), rows, dmtp->xn, stream);
        kernels::f32_to_bf16_bulk(dmtp->mix, normalized, rows * H, stream);
    };
    auto q4 = [&](const uint8_t* weight, const uint16_t* x, uint16_t* y, int n, int in) {
        project_q4_k(weight, x, y, B, n, in, x_q8, stream);
    };
    native_embed()->gather_dev(block_ids, B, x_f32, stream);
    kernels::f32_to_bf16_bulk(x_f32, residual, B * H, stream);
    kernels::f32_to_bf16_bulk(dmtp->first_head, dmtp->condition, H, stream);
    norm(dmtp->condition, dmtp->condition_norm, dmtp->condition, 1, stream);
    // The conditioner stays BF16 even when the block projections use Q4_K.
    dflash2::project(dmtp->condition_down, dmtp->condition, dmtp->gate, 1, rank, H, stream);
    dflash2::project(dmtp->condition_up, dmtp->gate, dmtp->condition, 1, H, rank, stream);
    dmtp_condition_stack(residual, dmtp->condition, dmtp->stack, stream);
    float* const attn_inj = dmtp->inj;
    float* const mlp_inj = dmtp->inj + B * hc;
    for (int i = 0; i < taps; ++i) {
        const auto& layer = layers[i];
        const auto& dl = dmtp->layers[i];
        read(dl.attn_hc, i > 0 ? mlp_inj : nullptr, attn_inj, B);
        q4(dl.attn_conv, normalized, delta, conv_coeffs, H);
        conv(normalized, delta, layer.attn_conv.base, convolved, B, false, nullptr, stream);
        kernels::native_quantize_q8_1_bf16(convolved, x_q8, H, B, stream);
        kernels::native_q4_k_mmvq_bf16(dl.qkv, x_q8, qkv_rows, H, dmtp_q + 2 * dmtp_kv, B, stream);
        dmtp_qkv(qkv_rows, layer.q_norm, layer.k_norm, q, k, v, pos_dev, stream);
        attention_mma(q, k, v, layer.context_k, layer.context_v, B, dmtp_dim, pos_dev, dmtp->prefix.cap,
                       i == taps - 1, attn_partial, attn, stream);
        kernels::native_q4_k_mmvq_bf16(dl.gate, x_q8, dmtp->gate, H, dmtp_q, B, stream);
        dmtp_gate(attn, dmtp->gate, stream);
        q4(dl.out, attn, out, H, dmtp_q);
        conv_post_f32(out, delta, layer.attn_conv.base, dmtp->block_out, B, 0, stream);

        read(dl.mlp_hc, attn_inj, mlp_inj, B);
        q4(dl.mlp_conv, normalized, delta, conv_coeffs, H);
        conv(normalized, delta, layer.mlp_conv.base, convolved, B, false, nullptr, stream);
        q4(static_cast<const uint8_t*>(layer.gate_up), convolved, gate_up, 2 * dmtp_ff, H);
        kernels::native_swiglu_quantize_q8_1_bf16(gate_up, x_q8, dmtp_ff, B, stream);
        kernels::native_q4_k_mmvq_bf16(layer.down, x_q8, out, dmtp_ff, H, B, stream);
        conv_post_f32(out, delta, layer.mlp_conv.base, dmtp->block_out, B, 1000.0f, stream);
    }
    read(dmtp->final_hc, mlp_inj, attn_inj, count);
    record_selector(normalized + H, block_ids + 1, count - 1);
}

void DFlash2::State::capture(int count) {
    if (graphs[tier][count]) return;
    copy_params(pos_dev, anchor_dev, block_ids, host_pos, host_anchor, host_ids, stream);
    record_block_forward(count);   // warm up the first launch before capture
    check(cudaStreamSynchronize(stream));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    copy_params(pos_dev, anchor_dev, block_ids, host_pos, host_anchor, host_ids, stream);
    record_block_forward(count);
    const int prefix = dmtp ? 1 : 0;
    check(cudaMemcpyAsync(host_drafts + prefix, selected, (size_t) (count - prefix) * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(host_conf + prefix, selected_conf, (size_t) (count - prefix) * sizeof(float),
                          cudaMemcpyDeviceToHost, stream));
    cudaGraph_t graph = nullptr;
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&graphs[tier][count], graph, 0));
    check(cudaGraphDestroy(graph));
    check(cudaGraphUpload(graphs[tier][count], stream));
    check(cudaStreamSynchronize(stream));
}

void DFlash2::State::block_forward(int32_t anchor, int64_t pos, int count, int32_t* drafts) {
    stage_params(anchor, pos);
    copy_params(pos_dev, anchor_dev, block_ids, host_pos, host_anchor, host_ids, stream);
    record_block_forward(count);
    check(cudaMemcpyAsync(drafts, selected, (size_t) count * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
}

uint64_t DFlash2::prefix_bytes(int64_t cells) const {
    return state_->dmtp ? state_->dmtp->prefix.backing(cells) : 0;
}

void DFlash2::limit_prefix(uint64_t bytes) {
    if (state_->dmtp) state_->dmtp->prefix.budget = bytes;
}

void DFlash2::prepare_request(int64_t n, bool reset, bool images) {
    State& s = *state_;
    if (reset) {
        s.start = 0;
        s.end = -1;
        s.tier_recent = 0;
        if (s.dmtp) s.dmtp->saved = {};
    }
    if (!s.dmtp) return;
    auto& prefix = s.dmtp->prefix;
    prefix.active = !images && prefix.fits(n);
    // Return unused backing before the target sizes its own KV pools.
    const int64_t keep = prefix.active ? std::min<int64_t>(n, prefix.cap) : 0;
    if (s.end > keep) s.end = -1;
    s.resize_dmtp(keep);
}

void DFlash2::State::note(int32_t token) {
    if (token < 0 || token >= vocab || kind[(size_t) token] != kNone || context_used == context_rows) return;
    kind[(size_t) token] = kContext;
    host_context[context_used++] = token;
}

// The noted tokens' ids into their context rows, ahead of the draft graph on its stream.
void DFlash2::State::flush_context() {
    if (context_flushed == context_used) return;
    check(cudaMemcpyAsync(draft_rows + n_base + context_flushed, host_context + context_flushed,
                          (size_t) (context_used - context_flushed) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    context_flushed = context_used;
}

void DFlash2::begin_request(const int64_t* prompt, int64_t n, int64_t resume) {
    State& s = *state_;
    if (s.dmtp && resume > 0 && s.end != resume) {
        s.dmtp->prefix.active = false;
        s.resize_dmtp(0);
    }
    if (!active() || !s.draft_rows) return;
    // the pinned ids of the last request's copies are reused; a failure here shows at the next draft
    (void) cudaStreamSynchronize(s.stream);
    for (int i = 0; i < s.context_used; ++i) s.kind[(size_t) s.host_context[i]] = State::kNone;
    if (s.context_used > 0)
        (void) cudaMemsetAsync(s.draft_rows + s.n_base, 0xff, (size_t) s.context_used * sizeof(int32_t), s.stream);
    s.context_used = s.context_flushed = 0;
    // the prompt's latest such tokens, which the reply is likelier to repeat
    int64_t from = 0;
    int distinct = 0;
    for (int64_t i = n - 1; i >= 0; --i) {
        const int64_t t = prompt[i];
        if (t < 0 || t >= vocab || s.kind[(size_t) t] != State::kNone) continue;
        if (distinct == context_prompt_rows) { from = i + 1; break; }
        s.kind[(size_t) t] = State::kContext;
        ++distinct;
    }
    for (int64_t i = from; i < n; ++i)
        if (prompt[i] >= 0 && prompt[i] < vocab && s.kind[(size_t) prompt[i]] == State::kContext)
            s.kind[(size_t) prompt[i]] = State::kNone;
    for (int64_t i = from; i < n; ++i) s.note((int32_t) prompt[i]);
}
bool DFlash2::uses_mtp() const { return state_->dmtp != nullptr; }
bool DFlash2::active() const { return !state_->dmtp || state_->dmtp->prefix.active; }
bool DFlash2::ready(int64_t next) const {
    return active() && state_->end == next && state_->start <= (uses_mtp() ? 0 : std::max<int64_t>(0, next - W + 1));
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

template<class Layer, class Byte>
bool transfer_prefix(const Layer& layer, Byte* host, int64_t at, int64_t rows) {
    return transfer_rows(host, layer.context_k, at, rows, dmtp_stride) &&
           transfer_rows(host, layer.context_v, at, rows, dmtp_stride);
}

template<class State, class Checkpoint>
bool transfer_context(State& s, Checkpoint& c, int64_t end) {
    const int64_t start = std::max<int64_t>(0, end - (s.dmtp ? W : W - 1));
    const size_t stride = s.dmtp ? dmtp_stride : s.shape.kv_width() * sizeof(uint16_t);
    if (cudaStreamSynchronize(s.stream) != cudaSuccess) return false;
    auto* host = c.draft.data() + sizeof(ContextHeader);
    for (int i = 0; i < taps - (s.dmtp ? 1 : 0); ++i) {
        const auto& layer = s.layers[i];
        for (auto* base : {layer.context_k, layer.context_v}) {
            for (int64_t at = start; at < end;) {
                const int64_t cell = at % W;
                const int64_t rows = std::min(end - at, W - cell);
                if (!transfer_rows(host, base, cell, rows, stride)) return false;
                at += rows;
            }
        }
    }
    if (s.dmtp) {
        const auto& layer = s.layers.back();
        constexpr int64_t page = DmtpContext::page;
        for (int64_t i = 0; i < end / page; ++i) {
            auto& saved = s.dmtp->saved[i];
            if constexpr (std::is_const_v<Checkpoint>) {
                const auto& p = c.draft_pages[i];
                if (!p || !transfer_prefix(layer, p->data.data(), i * page, page)) return false;
                saved = p;
            } else {
                auto p = saved.lock();
                if (!p) {
                    auto data = std::shared_ptr<ConversationDraftPage>(new ConversationDraftPage);
                    if (!transfer_prefix(layer, data->data.data(), i * page, page)) return false;
                    saved = p = std::move(data);
                }
                c.draft_pages.push_back(std::move(p));
            }
        }
        const int64_t tail = end % page;
        if (tail && !transfer_prefix(layer, host, end - tail, tail)) return false;
    }
    // A nonblocking prompt stream can consume the restored rows immediately.
    if constexpr (std::is_const_v<Checkpoint>) return cudaStreamSynchronize(nullptr) == cudaSuccess;
    return true;
}
}  // namespace

size_t DFlash2::context_bytes(int64_t pos, const std::vector<ConversationCheckpoint>* held) const {
    if (!state_->cache_context || pos <= 0 || !ready(pos)) return 0;
    const size_t pages = uses_mtp() ? (size_t) (pos / DmtpContext::page) : 0;
    size_t bytes = payload_bytes(*state_, pos) + pages * sizeof(DraftPagePtr);
    for (size_t i = 0; i < pages; ++i) {
        const auto p = state_->dmtp->saved[i].lock();
        if (!p || (held && std::none_of(held->begin(), held->end(), [&](const auto& c) {
                return i < c.draft_pages.size() && c.draft_pages[i] == p;
            }))) bytes += sizeof(ConversationDraftPage);
    }
    return bytes;
}

void DFlash2::save_context(ConversationCheckpoint& checkpoint) const {
    const auto end = (int64_t) checkpoint.ids.size();
    if (!context_bytes(end)) return;
    const ContextHeader h{state_->context_key, end};
    try {
        checkpoint.draft.resize(payload_bytes(*state_, end));
        if (uses_mtp()) checkpoint.draft_pages.reserve((size_t) (end / DmtpContext::page));
        std::memcpy(checkpoint.draft.data(), &h, sizeof h);
        if (transfer_context(*state_, checkpoint, end)) return;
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
    s.end = -1;
    if (s.dmtp) {
        if (!s.dmtp->prefix.fits(end) || checkpoint.draft_pages.size() != (size_t) (end / DmtpContext::page)) return false;
        // kv_fit has granted the prefix a budget. Mapping can still fail.
        if (end > s.dmtp->prefix.cap) s.resize_dmtp(end);
        if (!active() || end > s.dmtp->prefix.cap) return false;
    }
    if (!transfer_context(s, checkpoint, end)) {
        log::warn("qwada dflash2", "could not restore draft context");
        return false;
    }
    s.start = s.dmtp ? 0 : std::max<int64_t>(0, end - W + 1);
    s.end = end;
    return true;
}

bool DFlash2::wait(std::string& err) {
    const cudaError_t status = cudaStreamSynchronize(state_->stream);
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
        state_->append(features ? features : state_->prefill_features, pos, rows, (cudaStream_t) s);
        return true;
    } catch (const std::exception& e) {
        err = std::string("DFlash2 prompt context: ") + e.what();
        return false;
    }
}
bool DFlash2::commit_verify(int64_t pos, int rows, std::string& err) {
    try {
        // DMTP's span starts at the native MTP launch, which records its own start
        if (!state_->dmtp) decode_events().record(DecodeEvents::kDraftPre, state_->stream);
        state_->append(state_->verify_features, pos, rows, state_->stream);
        return true;
    } catch (const std::exception& e) {
        err = std::string("DFlash2 decode context: ") + e.what();
        return false;
    }
}
bool DFlash2::propose(int32_t anchor, int64_t pos, int count, int32_t* drafts, std::string& err,
                      const float* mtp_hidden, float* conf) {
    try {
        if (count < 1 || count >= block) throw std::runtime_error("DFlash2 draft count out of range");
        if (state_->dmtp) {
            if (count == 1) return wait(err);
            if (!mtp_hidden) throw std::runtime_error("DMTP requires the MTP head input");
            state_->host_drafts[0] = drafts[0];
            check(cudaMemcpyAsync(state_->dmtp->first_head, mtp_hidden, H * sizeof(float), cudaMemcpyDeviceToDevice,
                                  state_->stream));
        }
        if (State& s = *state_; s.draft_rows) {
            auto added = [&](int32_t token) { return token >= 0 && token < vocab && s.kind[(size_t) token] == State::kAdded; };
            if (added(anchor) || (s.dmtp && added(drafts[0]))) s.tier_recent = 32;
            s.tier = s.tier_recent > 0 ? 1 : 0;
            if (s.tier_recent > 0) --s.tier_recent;
            s.note(anchor);
            if (s.dmtp) s.note(drafts[0]);
            s.flush_context();
        }
        state_->stage_params(anchor, pos);
        auto& graph = state_->graphs[state_->tier][count];
        if (!graph) state_->capture(count);
        check(cudaGraphLaunch(graph, state_->stream));
        decode_events().record(DecodeEvents::kDraftPost, state_->stream);
        if (launch_hook_) {
            auto hook = std::move(launch_hook_);
            launch_hook_ = nullptr;
            hook();
        }
        check(cudaStreamSynchronize(state_->stream));
        std::copy_n(state_->host_drafts, count, drafts);
        if (conf) std::copy_n(state_->host_conf + (state_->dmtp ? 1 : 0), count - (state_->dmtp ? 1 : 0),
                              conf + (state_->dmtp ? 1 : 0));
        return true;
    } catch (const std::exception& e) {
        err = std::string("DFlash2 draft: ") + e.what();
        return false;
    }
}
}  // namespace qwada::core
