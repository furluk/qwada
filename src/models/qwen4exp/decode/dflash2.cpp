#include "dflash2_state.hpp"

#include "qwada/kernels/elementwise.hpp"
#include "qwada/kernels/native_mmvq.hpp"
#include "qwada/kernels/sampler.hpp"
#include "qwada/models/qwen4exp/kernels/q80_vhead.hpp"

#include <algorithm>
#include <stdexcept>

namespace qwada::core {
using namespace dflash2;

DFlash2::DFlash2() = default;
DFlash2::~DFlash2() = default;

DFlash2::State::~State() {
    if (stream) cudaStreamSynchronize(stream);
    for (cudaGraphExec_t& graph : graphs) if (graph) cudaGraphExecDestroy(graph);
    for (void* ptr : allocations) cudaFree(ptr);
    for (void* ptr : pinned) cudaFreeHost(ptr);
    if (stream) cudaStreamDestroy(stream);
}

void DFlash2::State::init(const NativeHead& native) {
    if (!native.loaded() || native_embed() == nullptr)
        throw std::runtime_error("the target must provide its native token embedding and output head");
    head = &native;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    prefill_features = allocate<uint16_t>(W * H * taps);
    verify_features = allocate<uint16_t>(B * H * taps);
    context = allocate<uint16_t>(W * H);
    context_kv = allocate<uint16_t>(W * 2 * kv);
    residual = allocate<uint16_t>(B * H);
    normalized = allocate<uint16_t>(B * H);
    convolved = allocate<uint16_t>(B * H);
    delta = allocate<uint16_t>(B * conv_coeffs);
    qkv_rows = allocate<uint16_t>(B * (H + 2 * kv));
    q = allocate<uint16_t>(B * H);
    k = allocate<uint16_t>(B * kv);
    v = allocate<uint16_t>(B * kv);
    attn = allocate<uint16_t>(B * H);
    out = allocate<uint16_t>(B * H);
    gate_up = allocate<uint16_t>(B * 2 * ff);
    activated = allocate<uint16_t>(B * ff);
    selector_rows = allocate<uint16_t>((B - 1) * rank);
    x_f32 = allocate<float>(B * H);
    attn_partial = allocate<float>(B * heads * tiles * (dim + 2));
    logits = allocate<float>((B - 1) * vocab);
    head_q8 = allocate<uint8_t>(kernels::native_q8_1_bytes(H, B - 1));
    block_ids = allocate<int32_t>(B);
    candidate_ids = allocate<int32_t>((B - 1) * top_k);
    selected = allocate<int32_t>(B - 1);
    pos_dev = allocate<int64_t>(1);
    anchor_dev = allocate<int32_t>(1);
    host_pos = allocate_host<int64_t>(1);
    host_anchor = allocate_host<int32_t>(1);
    host_ids = allocate_host<int32_t>(B);
    host_drafts = allocate_host<int32_t>(B - 1);
}

void DFlash2::State::project(const uint16_t* x, const uint16_t* w, uint16_t* y, int rows, int n, int in,
                             cudaStream_t s) {
    dflash2::project(w, x, y, rows, n, in, s);
}

void DFlash2::State::append(const uint16_t* features, int64_t pos, int rows, cudaStream_t s) {
    if (rows == 0) return;
    project(features, fc, context, rows, H, taps * H, s);
    norm(context, hidden_norm, context, rows, s);
    for (const auto& layer : layers) {
        project(context, layer.qkv + H * H, context_kv, rows, 2 * kv, H, s);
        dflash2::qkv(context_kv, nullptr, layer.k_norm, nullptr, layer.context_k, layer.context_v, rows, pos, s);
    }
    check(cudaGetLastError());
    if (end != pos) start = pos;
    end = pos + rows;
    start = std::max(start, end - W);
}

void DFlash2::State::stage_params(int32_t anchor, int64_t pos) {
    std::array<int32_t, B> ids;
    ids.fill(mask);
    ids[0] = anchor;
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
    native_embed()->gather_dev(block_ids, B, x_f32, stream);
    kernels::f32_to_bf16_bulk(x_f32, residual, B * H, stream);
    for (const auto& layer : layers) {
        auto apply_conv = [&](const Conv& weights, const uint16_t* input_norm) {
            norm(residual, input_norm, normalized, B, stream);
            project(normalized, weights.projection, delta, B, conv_coeffs, H, stream);
            conv(normalized, delta, weights.base, convolved, false, nullptr, stream);
        };
        apply_conv(layer.attn_conv, layer.input_norm);
        project(convolved, layer.qkv, qkv_rows, B, H + 2 * kv, H, stream);
        qkv_dev(qkv_rows, layer.q_norm, layer.k_norm, q, k, v, B, pos_dev, stream);
        attention_dev(q, k, v, layer.context_k, layer.context_v, pos_dev, attn_partial, attn, stream);
        project(attn, layer.out, out, B, H, H, stream);
        conv(out, delta, layer.attn_conv.base, nullptr, true, residual, stream);

        apply_conv(layer.mlp_conv, layer.post_attn_norm);
        project(convolved, layer.gate_up, gate_up, B, 2 * ff, H, stream);
        swiglu(gate_up, activated, stream);
        project(activated, layer.down, out, B, H, ff, stream);
        conv(out, delta, layer.mlp_conv.base, nullptr, true, residual, stream);
    }
    norm(residual + H, final_norm, normalized, count, stream);
    widen(normalized, x_f32, count * H, stream);
    kernels::native_quantize_q8_1(x_f32, head_q8, H, count, stream);
    if (head->planes()) kernels::q80p_mmvq(head->weights(), head_q8, logits, H, vocab, count, stream);
    else kernels::native_mmvq(head->type(), head->weights(), head_q8, logits, H, vocab, count, stream);
    kernels::SamplerParams params;
    params.top_k = top_k;
    params.top_p = 1;
    params.n_top = top_k;
    params.top_ids = candidate_ids;
    kernels::sample_tokens(logits, count, vocab, nullptr, 0, params, selected, stream);
    project(normalized, selector, selector_rows, count, rank, H, stream);
    select_dev(logits, candidate_ids, selector_rows, predecessor, successor, anchor_dev, count, selected, stream);
    check(cudaGetLastError());
}

void DFlash2::State::capture(int count) {
    if (graphs[count]) return;
    copy_params(pos_dev, anchor_dev, block_ids, host_pos, host_anchor, host_ids, stream);
    record_block_forward(count);   // warm up the first launch before capture
    check(cudaStreamSynchronize(stream));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    copy_params(pos_dev, anchor_dev, block_ids, host_pos, host_anchor, host_ids, stream);
    record_block_forward(count);
    check(cudaMemcpyAsync(host_drafts, selected, (size_t) count * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    cudaGraph_t graph = nullptr;
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&graphs[count], graph, 0));
    check(cudaGraphDestroy(graph));
    check(cudaGraphUpload(graphs[count], stream));
    check(cudaStreamSynchronize(stream));
}

void DFlash2::State::block_forward(int32_t anchor, int64_t pos, int count, int32_t* drafts) {
    stage_params(anchor, pos);
    copy_params(pos_dev, anchor_dev, block_ids, host_pos, host_anchor, host_ids, stream);
    record_block_forward(count);
    check(cudaMemcpyAsync(drafts, selected, (size_t) count * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
}

void DFlash2::reset() { state_->start = 0; state_->end = -1; }
bool DFlash2::ready(int64_t next) const {
    return state_->end == next && state_->start <= std::max<int64_t>(0, next - W + 1);
}
bool DFlash2::wait(std::string& err) {
    const cudaError_t status = cudaStreamSynchronize(state_->stream);
    if (status == cudaSuccess) return true;
    err = std::string("DFlash2: ") + cudaGetErrorString(status);
    return false;
}

namespace {
int capture_slot(int64_t layer) {
    const auto& layers = DFlash2::capture_layers;
    const auto it = std::find(layers.begin(), layers.end(), layer);
    return it == layers.end() ? -1 : (int) (it - layers.begin());
}
}

bool DFlash2::tap_prefill(int64_t layer, const uint16_t* rows, int count, void* s, std::string& err) {
    const int slot = capture_slot(layer);
    if (slot < 0 || count == 0) return true;
    const auto status = cudaMemcpy2DAsync(state_->prefill_features + slot * H, taps * H * 2,
                                          rows, H * 2, H * 2, count, cudaMemcpyDeviceToDevice, (cudaStream_t) s);
    if (status == cudaSuccess) return true;
    err = std::string("DFlash2 feature capture: ") + cudaGetErrorString(status);
    return false;
}
void DFlash2::tap_verify(int64_t layer, const float* rows, int count, void* s) {
    const int slot = capture_slot(layer);
    if (slot >= 0) capture(rows, state_->verify_features, count, slot, (cudaStream_t) s);
}
bool DFlash2::commit_prefill(int64_t pos, int rows, void* s, std::string& err) {
    try {
        state_->append(state_->prefill_features, pos, rows, (cudaStream_t) s);
        return true;
    } catch (const std::exception& e) {
        err = std::string("DFlash2 prompt context: ") + e.what();
        return false;
    }
}
bool DFlash2::commit_verify(int64_t pos, int rows, std::string& err) {
    try {
        state_->append(state_->verify_features, pos, rows, state_->stream);
        return true;
    } catch (const std::exception& e) {
        err = std::string("DFlash2 decode context: ") + e.what();
        return false;
    }
}
bool DFlash2::propose(int32_t anchor, int64_t pos, int count, int32_t* drafts, std::string& err) {
    try {
        if (count < 1 || count >= block) throw std::runtime_error("DFlash2 draft count out of range");
        state_->stage_params(anchor, pos);
        if (!state_->graphs[count]) state_->capture(count);
        check(cudaGraphLaunch(state_->graphs[count], state_->stream));
        check(cudaStreamSynchronize(state_->stream));
        std::copy_n(state_->host_drafts, count, drafts);
        return true;
    } catch (const std::exception& e) {
        err = std::string("DFlash2 draft: ") + e.what();
        return false;
    }
}
}  // namespace qwada::core
