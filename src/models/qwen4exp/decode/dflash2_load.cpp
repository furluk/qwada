#include "dflash2_state.hpp"

#include "qwada/core/model_file.hpp"
#include "qwada/ggml/ggml.h"
#include "qwada/kernels/bf16_bits.hpp"
#include "qwada/log.hpp"
#include "qwada/platform/mapped_file.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <span>
#include <thread>

namespace qwada::core {
namespace {
using namespace dflash2;

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

const Json& member(const Json& j, const char* key) {
    if (const Json* value = j.get(key)) return *value;
    throw std::runtime_error(std::string("missing ") + key);
}

void integer(const Json& j, const char* key, int64_t expected) {
    const Json& x = member(j, key);
    require(x.type == Json::Type::Int && x.i64() == expected, std::string("unsupported ") + key);
}

qwada::platform::MappedFile map(const std::string& path) {
    std::string err;
    auto file = qwada::platform::MappedFile::open_ro(path, &err);
    require(file.has_value(), path + ": " + err);
    return std::move(*file);
}

Json json(const uint8_t* bytes, size_t len) {
    Json root;
    std::string err;
    if (!parse_json(reinterpret_cast<const char*>(bytes), len, root, err)) throw std::runtime_error(err);
    require(root.is_object(), "expected a JSON object");
    return root;
}

Json checkpoint_config(const std::string& path) {
    const auto file = map(path);
    require(file.size() < 1u << 20, "invalid DFlash2 configuration size");
    return json(file.data(), (size_t) file.size());
}

bool mtp_checkpoint(const Json& cfg) {
    const Json* detail = cfg.get("dflash_config");
    const Json* mtp = detail ? detail->get("mtp_prefix") : nullptr;
    return mtp && mtp->b;
}

void check_config(const Json& cfg, bool dmtp) {
    const Json& arch = member(cfg, "architectures");
    require(arch.type == Json::Type::Array && arch.items.size() == 1 && arch.items[0].s == "DFlash2DraftModel",
            "expected DFlash2DraftModel");
    integer(cfg, "hidden_size", H);
    integer(cfg, "intermediate_size", dmtp ? dmtp_ff : ff);
    integer(cfg, "num_hidden_layers", taps);
    integer(cfg, "num_attention_heads", heads);
    integer(cfg, "num_key_value_heads", kv_heads);
    integer(cfg, "head_dim", dmtp ? dmtp_dim : dim);
    integer(cfg, "sliding_window", dmtp ? W + 1 : W);
    integer(cfg, "vocab_size", vocab);
    require(member(cfg, "is_causal").b != dmtp && member(cfg, "use_sliding_window").b &&
            member(cfg, "rope_theta").num() == 10000000 &&
            member(cfg, "rms_norm_eps").num() == 1e-6 && !member(cfg, "attention_bias").b &&
            member(cfg, "hidden_act").s == "silu", "unsupported layer configuration");
    const Json& detail = member(cfg, "dflash_config");
    integer(detail, "block_size", B);
    integer(detail, "conv_kernel_size", 2);
    integer(detail, "conv_group_size", 16);
    integer(detail, "selector_rank", rank);
    integer(detail, "selector_top_k", top_k);
    integer(detail, "mask_token_id", dmtp ? dmtp_mask : mask);
    const Json& ids = member(detail, "target_layer_ids");
    require(ids.type == Json::Type::Array && ids.items.size() == taps, "unsupported tap count");
    if (dmtp) {
        integer(detail, "swa_window_size", W);
        integer(detail, "hc_count", 4);
        integer(detail, "hc_lowrank", rank);
        integer(detail, "mtp_t1_residual_rank", rank);
        integer(detail, "known_prefix_tokens", 2);
        integer(detail, "total_proposal_token_count", B);
        integer(detail, "mtp_t1_input_slot", 1);
        integer(detail, "dflash_proposal_token_count", B - 2);
        const Json& centered = member(detail, "zero_centered_gamma");
        require(member(detail, "mtp_t1_residual_type").s == "frozen_t1_lowrank_rmsnorm" &&
                member(detail, "mask_mode").s == "consecutive" &&
                member(detail, "target_hidden_source").s == "post_next_hc_mix" &&
                member(cfg, "partial_rotary_factor").num() == 0.25 &&
                member(detail, "mtp_t1_residual_eps").num() == 1e-6 &&
                !member(detail, "mtp_t1_residual_norm_zero_centered_gamma").b &&
                member(detail, "use_hc").b && member(detail, "use_final_hc_mixer").b &&
                member(detail, "use_attn_output_gate").b && member(detail, "hc_per_branch_norm").b &&
                member(centered, "block_norms").b && member(centered, "hidden_norm").b && member(centered, "hc_norm").b &&
                member(detail, "clip_mlp_output").num() == 1000 && member(detail, "clip_attn_output").type == Json::Type::Null,
                "unsupported DMTP configuration");
        const Json& full = member(detail, "full_attention_layer_ids");
        require(full.type == Json::Type::Array && full.items.size() == 1 && full.items[0].i64() == taps - 1,
                "unsupported DMTP full attention layout");
        const Json& slots = member(detail, "scored_query_slots");
        require(slots.type == Json::Type::Array && slots.items.size() == B - 2, "unsupported DMTP score slots");
        for (int i = 0; i < B - 2; ++i)
            require(slots.items[i].i64() == i + 1, "unexpected DMTP score slot");
    } else {
        require(member(cfg, "rope_is_neox_style").b && !member(cfg, "attention_sink_bias").b &&
                !member(cfg, "has_embed_tokens").b && !member(cfg, "use_gemma_norm").b, "unsupported layer configuration");
        require(member(detail, "attention_mode").s == "gqa" && member(detail, "output_multiplier").num() == 1 &&
                member(detail, "final_logit_softcapping").type == Json::Type::Null, "unsupported selector configuration");
    }
    const auto& layers = dmtp ? dmtp_capture_layers : DFlash2::capture_layers;
    for (int i = 0; i < taps; ++i)
        require(ids.items[i].i64() == layers[i] - 1, "unexpected Qwen4 tap layer");
}

struct TensorFile {
    explicit TensorFile(const std::string& path) : file(map(path)) {
        require(file.size() >= 8, "truncated safetensors header");
        uint64_t size = 0;
        std::memcpy(&size, file.data(), 8);
        require(size <= file.size() - 8 && size <= 16u << 20, "invalid safetensors header size");
        index = json(file.data() + 8, (size_t) size);
        start = 8 + size;
    }
    std::span<const uint8_t> bf16_tensor(const std::string& name, std::initializer_list<int> shape) const {
        const Json& entry = member(index, name.c_str());
        const Json& dims = member(entry, "shape");
        const Json& offsets = member(entry, "data_offsets");
        require(member(entry, "dtype").s == "BF16" && dims.type == Json::Type::Array && dims.items.size() == shape.size() &&
                offsets.type == Json::Type::Array && offsets.items.size() == 2, "invalid tensor " + name);
        size_t count = 1, i = 0;
        for (const int d : shape) {
            require(dims.items[i++].i64() == d, "unexpected shape for " + name);
            count *= (size_t) d;
        }
        const uint64_t lo = offsets.items[0].u64(), hi = offsets.items[1].u64();
        require(offsets.items[0].type == Json::Type::Int && offsets.items[1].type == Json::Type::Int &&
                !offsets.items[0].neg && !offsets.items[1].neg && lo <= hi && hi - lo == count * 2 &&
                hi <= file.size() - start, "invalid offsets for " + name);
        return {file.data() + start + lo, count * sizeof(uint16_t)};
    }

    void upload(const std::string& name, std::initializer_list<int> shape, uint16_t* dst) const {
        const auto src = bf16_tensor(name, shape);
        check(cudaMemcpy(dst, src.data(), src.size(), cudaMemcpyHostToDevice));
    }

    void upload_q4_k(const std::string& name, int out, int in, uint8_t* dst) const {
        const auto src = bf16_tensor(name, {out, in});
        const size_t row_bytes = ggml_row_size(GGML_TYPE_Q4_K, in);
        const auto pack = ggml_get_type_traits(GGML_TYPE_Q4_K)->from_float_ref;
        std::vector<uint8_t> quantized(row_bytes * out);
        std::atomic<bool> finite{true};
        const int workers = (int) std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
        {
            std::vector<std::jthread> jobs;
            for (int worker = 0; worker < workers; ++worker) {
                jobs.emplace_back([&, worker] {
                    std::array<float, taps * H> row;
                    for (int r = worker; r < out; r += workers) {
                        const auto* input = src.data() + (size_t) r * in * sizeof(uint16_t);
                        for (int j = 0; j < in; ++j) {
                            uint16_t bits;
                            std::memcpy(&bits, input + j * sizeof(bits), sizeof(bits));
                            row[j] = kernels::f32_from_bf16(bits);
                        }
                        if (!std::all_of(row.begin(), row.begin() + in, [](float x) { return std::isfinite(x); })) {
                            finite.store(false, std::memory_order_relaxed);
                            return;
                        }
                        pack(row.data(), quantized.data() + (size_t) r * row_bytes, in);
                    }
                });
            }
        }
        require(finite.load(std::memory_order_relaxed), "non-finite tensor " + name);
        check(cudaMemcpy(dst, quantized.data(), quantized.size(), cudaMemcpyHostToDevice));
    }
    qwada::platform::MappedFile file;
    Json index;
    uint64_t start = 0;
};
}  // namespace

bool DFlash2::uses_mtp(const std::string& directory) {
    try {
        return !directory.empty() && mtp_checkpoint(checkpoint_config(directory + "/config.json"));
    } catch (const std::exception&) {
        return false;
    }
}

bool DFlash2::load(const std::string& directory, const NativeHead& head, int64_t n_vocab, int context_cap,
                   const std::vector<int32_t>& draft_vocab, std::string& err) {
    using namespace dflash2;
    try {
        require(n_vocab == vocab, "unsupported target vocabulary");
        const Json cfg = checkpoint_config(directory + "/config.json");
        const bool dmtp = mtp_checkpoint(cfg);
        check_config(cfg, dmtp);
        if (dmtp) require(context_cap > 0 && context_cap <= member(cfg, "max_position_embeddings").i64(),
                          "DMTP context exceeds the draft position limit");
        const TensorFile file(directory + "/model.safetensors");
        auto next = std::make_unique<State>();
        auto load = [&]<typename... Dims>(const std::string& name, Dims... dim) {
            auto* dst = next->allocate<uint16_t>((size_t{1} * ... * dim));
            file.upload(name, {dim...}, dst);
            return dst;
        };
        auto load_q4 = [&](const std::string& name, int out, int in) {
            auto* dst = next->allocate<uint8_t>(out * ggml_row_size(GGML_TYPE_Q4_K, in));
            file.upload_q4_k(name, out, in, dst);
            return dst;
        };
        auto load_hc = [&](const std::string& p, bool inject) {
            const auto raw_norm = file.bf16_tensor(p + "hc_norm.weight", {hc * H});
            std::array<float, hc * H> gamma;
            for (size_t i = 0; i < gamma.size(); ++i) {
                uint16_t bits;
                std::memcpy(&bits, raw_norm.data() + i * sizeof(bits), sizeof(bits));
                gamma[i] = 1.0f + kernels::f32_from_bf16(bits);
            }
            auto* norm = next->allocate<float>(gamma.size());
            check(cudaMemcpy(norm, gamma.data(), sizeof(gamma), cudaMemcpyHostToDevice));
            return State::Hc{norm, load(p + "input_mix_weight_down.weight", rank, hc * H),
                            load(p + "input_mix_weight_up.weight", hc * H, rank),
                            inject ? load(p + "block_inject_weight.weight", hc, hc * H) : nullptr};
        };
        if (dmtp) {
            next->dmtp = std::make_unique<State::Dmtp>();
            next->dmtp->cap = context_cap;
            next->dmtp->fc = load_q4("fc.weight", H, taps * H);
            next->dmtp->final_hc = load_hc("hc_mixer.", false);
            next->dmtp->condition_norm = load("mtp_prefix_conditioner.norm.weight", H);
            next->dmtp->condition_down = load("mtp_prefix_conditioner.down_proj.weight", rank, H);
            next->dmtp->condition_up = load("mtp_prefix_conditioner.proj.weight", H, rank);
        } else {
            next->fc = load("fc.weight", H, taps * H);
            next->final_norm = load("norm.weight", H);
        }
        next->hidden_norm = load("hidden_norm.weight", H);
        next->selector = load("candidate_selector.hidden_projection.weight", rank, H);
        next->predecessor = load("candidate_selector.predecessor_codebook", vocab, rank);
        next->successor = load("candidate_selector.successor_codebook", vocab, rank);
        for (int i = 0; i < taps; ++i) {
            auto& layer = next->layers[i];
            const std::string p = "layers." + std::to_string(i) + ".";
            const int hd = dmtp ? dmtp_dim : dim;
            const int width = dmtp ? dmtp_ff : ff;
            layer.q_norm = load(p + "self_attn.q_norm.weight", hd);
            layer.k_norm = load(p + "self_attn.k_norm.weight", hd);
            if (dmtp) {
                auto& dl = next->dmtp->layers[i];
                dl.attn_hc = load_hc(p + "attn_hc.", true);
                dl.mlp_hc = load_hc(p + "mlp_hc.", true);
                const auto row_bytes = ggml_row_size(GGML_TYPE_Q4_K, H);
                auto* qkv = next->allocate<uint8_t>((dmtp_q + 2 * dmtp_kv) * row_bytes);
                file.upload_q4_k(p + "self_attn.q_proj.weight", dmtp_q, H, qkv);
                file.upload_q4_k(p + "self_attn.k_proj.weight", dmtp_kv, H, qkv + dmtp_q * row_bytes);
                file.upload_q4_k(p + "self_attn.v_proj.weight", dmtp_kv, H, qkv + (dmtp_q + dmtp_kv) * row_bytes);
                dl.qkv = qkv;
                dl.kv = qkv + dmtp_q * row_bytes;
                dl.out = load_q4(p + "self_attn.o_proj.weight", H, dmtp_q);
                dl.gate = load_q4(p + "self_attn.output_gate_proj.weight", dmtp_q, H);
                dl.attn_conv = load_q4(p + "attention_conv.kernel_projection.weight", conv_coeffs, H);
                dl.mlp_conv = load_q4(p + "mlp_conv.kernel_projection.weight", conv_coeffs, H);
                layer.attn_conv.base = load(p + "attention_conv.base_kernel", 2, 2, H);
                layer.mlp_conv.base = load(p + "mlp_conv.base_kernel", 2, 2, H);
            } else {
                layer.input_norm = load(p + "input_layernorm.weight", H);
                layer.post_attn_norm = load(p + "post_attention_layernorm.weight", H);
                layer.out = load(p + "self_attn.o_proj.weight", H, H);
                layer.qkv = next->allocate<uint16_t>((H + 2 * kv) * H);
                file.upload(p + "self_attn.q_proj.weight", {H, H}, layer.qkv);
                file.upload(p + "self_attn.k_proj.weight", {kv, H}, layer.qkv + H * H);
                file.upload(p + "self_attn.v_proj.weight", {kv, H}, layer.qkv + (H + kv) * H);
                layer.attn_conv = {load(p + "attention_conv.base_kernel", 2, 2, H),
                                   load(p + "attention_conv.kernel_projection.weight", conv_coeffs, H)};
                layer.mlp_conv = {load(p + "mlp_conv.base_kernel", 2, 2, H),
                                  load(p + "mlp_conv.kernel_projection.weight", conv_coeffs, H)};
            }
            const size_t gate_bytes = width * ggml_row_size(GGML_TYPE_Q4_K, H);
            layer.gate_up = next->allocate<uint8_t>(2 * gate_bytes);
            file.upload_q4_k(p + "mlp.gate_proj.weight", width, H, layer.gate_up);
            file.upload_q4_k(p + "mlp.up_proj.weight", width, H, layer.gate_up + gate_bytes);
            layer.down = load_q4(p + "mlp.down_proj.weight", H, width);
            const size_t cells = dmtp ? (size_t) (i == taps - 1 ? context_cap : W) * dmtp_kv : W * kv;
            layer.context_k = next->allocate<uint16_t>(cells);
            layer.context_v = next->allocate<uint16_t>(cells);
        }
        next->init(head);
        // the draft vocabulary's rows of a Q6_K head; another head is scored whole
        if (!draft_vocab.empty() && head.type() == GGML_TYPE_Q6_K && !head.planes()) {
            for (const int32_t id : draft_vocab) require(id >= 0 && id < vocab, "draft vocabulary id out of range");
            int n_base = (int) draft_vocab.size();
            for (size_t i = 1; i < draft_vocab.size(); ++i)
                if (draft_vocab[i] < draft_vocab[i - 1]) { n_base = (int) i; break; }
            require(n_base >= top_k, "draft vocabulary too small");
            std::vector<int32_t> rows(draft_vocab.size() + context_rows, -1);
            std::copy_n(draft_vocab.begin(), n_base, rows.begin());
            std::copy(draft_vocab.begin() + n_base, draft_vocab.end(), rows.begin() + n_base + context_rows);
            next->draft_rows = next->allocate<int32_t>(rows.size());
            check(cudaMemcpy(next->draft_rows, rows.data(), rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            next->host_context = next->allocate_host<int32_t>(context_rows);
            next->n_base = n_base;
            next->n_rows = (int) rows.size();
            next->kind.assign(vocab, State::kNone);
            for (size_t i = 0; i < draft_vocab.size(); ++i)
                next->kind[(size_t) draft_vocab[i]] = (int) i < n_base ? State::kBase : State::kAdded;
        }
        state_ = std::move(next);
        qwada::log::info("qwada dflash2", "%s, %d layers, %d proposals, %d context cells, head rows %d (%d base)",
                         dmtp ? "DMTP Q4_K projections" : "Q4_K FFN", taps, B - 1, dmtp ? context_cap : W,
                         state_->draft_rows ? state_->n_rows - context_rows : vocab,
                         state_->draft_rows ? state_->n_base : vocab);
        return true;
    } catch (const std::exception& e) {
        err = std::string("DFlash2: ") + e.what();
        return false;
    }
}
}  // namespace qwada::core
