#include "dflash2_state.hpp"

#include "qwada/core/model_file.hpp"
#include "qwada/core/conversation_store.hpp"
#include "qwada/core/diag.hpp"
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

void check_config(const Json& cfg, bool dmtp, bool flash_next) {
    const Shape shape = flash_next ? flash : a3b;
    require(!flash_next || !dmtp, "DMTP requires Qwen4-35B-A3B");
    const Json& arch = member(cfg, "architectures");
    require(arch.type == Json::Type::Array && arch.items.size() == 1 && arch.items[0].s == "DFlash2DraftModel",
            "expected DFlash2DraftModel");
    integer(cfg, "hidden_size", shape.width);
    integer(cfg, "intermediate_size", dmtp ? dmtp_ff : shape.intermediate);
    integer(cfg, "num_hidden_layers", taps);
    integer(cfg, "num_attention_heads", shape.queries);
    integer(cfg, "num_key_value_heads", shape.keys);
    integer(cfg, "head_dim", dmtp ? dmtp_dim : dim);
    integer(cfg, "sliding_window", dmtp ? W + 1 : W);
    integer(cfg, "vocab_size", vocab);
    require(member(cfg, "is_causal").b == (!dmtp && !flash_next) && member(cfg, "use_sliding_window").b &&
            member(cfg, "rms_norm_eps").num() == 1e-6 && !member(cfg, "attention_bias").b &&
            member(cfg, "hidden_act").s == "silu", "unsupported layer configuration");
    if (flash_next) {
        integer(cfg, "num_target_layers", 48);
        integer(cfg, "max_position_embeddings", 262144);
        const auto& types = member(cfg, "layer_types");
        require(types.type == Json::Type::Array && types.items.size() == taps, "unsupported layer types");
        for (const auto& type : types.items)
            require(type.s == "sliding_attention", "expected sliding attention in every Flash-Next layer");
        const auto& rope = member(cfg, "rope_parameters");
        require(member(rope, "rope_theta").num() == 10000 && member(rope, "rope_type").s == "default",
                "unsupported Flash-Next rotary configuration");
    } else require(member(cfg, "rope_theta").num() == 10000000, "unsupported Qwen4 rotary configuration");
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
    } else if (!flash_next) {
        require(member(cfg, "rope_is_neox_style").b && !member(cfg, "attention_sink_bias").b &&
                !member(cfg, "has_embed_tokens").b && !member(cfg, "use_gemma_norm").b, "unsupported layer configuration");
        require(member(detail, "attention_mode").s == "gqa" && member(detail, "output_multiplier").num() == 1 &&
                member(detail, "final_logit_softcapping").type == Json::Type::Null, "unsupported selector configuration");
    }
    const auto& layers = dmtp ? dmtp_capture_layers : flash_next ? flash_capture_layers : DFlash2::capture_layers;
    for (int i = 0; i < taps; ++i)
        require(ids.items[i].i64() == layers[i] - 1, "unexpected target tap layer");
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
                    std::vector<float> row(in);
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
                   const std::vector<int32_t>& draft_vocab, std::string& err, bool flash_next, int slots) {
    using namespace dflash2;
    try {
        require(n_vocab == vocab, "unsupported target vocabulary");
        const Json cfg = checkpoint_config(directory + "/config.json");
        const bool dmtp = mtp_checkpoint(cfg);
        check_config(cfg, dmtp, flash_next);
        if (dmtp) {
            const double p = exp_flag("dmtp_min_prob", 0.0);
            require(p >= 0.0 && p <= 1.0, "dmtp_min_prob must be between 0 and 1");
        }
        const Shape shape = flash_next ? flash : a3b;
        const int h = shape.width, keys = shape.kv_width(), queries = shape.q_width();
        const double quant = dmtp ? 2 : exp_flag("dflash_quant", 1);
        require(quant == 0 || quant == 1 || quant == 2 || quant == 3,
                "dflash_quant must be 0 (BF16), 1 (Q4_K FFN), 2 (Q4_K projections) or 3 (also Q4_K codebooks)");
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
        next->cache_context = !dmtp || exp_flag("dmtp_cache", 0) != 0;
        if (next->cache_context) {
            // Include the projection mode and the exact weights. A changed
            // drafter can still use the saved target model state.
            const uint64_t mode = 0x4446320100000000ull | ((uint64_t) dmtp << 9) |
                                  ((uint64_t) flash_next << 8) | (uint64_t) quant;
            next->context_key = conversation_store_hash(file.file.data(), file.file.size(), mode);
        }
        next->shape = shape;
        next->flash_next = flash_next;
        next->q4_ffn = quant >= 1;
        next->q4_projections = quant >= 2;
        next->q4_codebooks = quant == 3;
        auto projection = [&](const std::string& name, int out, int in) -> const void* {
            if (next->q4_projections) return load_q4(name, out, in);
            return load(name, out, in);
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
            // The injection's rows follow the down projection's, in a group of eight.
            const int rows = rank + (inject ? 8 : 0);
            auto* down = next->allocate<uint16_t>((size_t) rows * hc * H);
            check(cudaMemset(down + (size_t) rank * hc * H, 0, (size_t) (rows - rank) * hc * H * sizeof(uint16_t)));
            file.upload(p + "input_mix_weight_down.weight", {rank, hc * H}, down);
            if (inject) file.upload(p + "block_inject_weight.weight", {hc, hc * H}, down + (size_t) rank * hc * H);
            return State::Hc{norm, down, load(p + "input_mix_weight_up.weight", hc * H, rank)};
        };
        if (dmtp) {
            next->dmtp = std::make_unique<State::Dmtp>();
            const int64_t positions = member(cfg, "max_position_embeddings").i64();
            next->conversations.resize((size_t) slots + 1);
            for (auto& own : next->conversations) {
                own.prefix = std::make_unique<DmtpContext>();
                if (!own.prefix->open(context_cap, positions, err, slots == 0)) throw std::runtime_error(err);
            }
            next->dmtp->fc = load_q4("fc.weight", H, taps * H);
            next->dmtp->final_hc = load_hc("hc_mixer.", false);
            next->dmtp->condition_norm = load("mtp_prefix_conditioner.norm.weight", H);
            next->dmtp->condition_down = load("mtp_prefix_conditioner.down_proj.weight", rank, H);
            next->dmtp->condition_up = load("mtp_prefix_conditioner.proj.weight", H, rank);
        } else {
            next->fc = projection("fc.weight", h, taps * h);
            next->final_norm = load("norm.weight", h);
        }
        next->hidden_norm = load("hidden_norm.weight", h);
        next->selector = load("candidate_selector.hidden_projection.weight", rank, h);
        auto codebook = [&](const std::string& name) -> const void* {
            if (next->q4_codebooks) return load_q4(name, vocab, rank);
            return load(name, vocab, rank);
        };
        next->predecessor = codebook("candidate_selector.predecessor_codebook");
        next->successor = codebook("candidate_selector.successor_codebook");
        for (int i = 0; i < taps; ++i) {
            auto& layer = next->layers[i];
            const std::string p = "layers." + std::to_string(i) + ".";
            const int hd = dmtp ? dmtp_dim : dim;
            const int width = dmtp ? dmtp_ff : shape.intermediate;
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
                layer.input_norm = load(p + "input_layernorm.weight", h);
                layer.post_attn_norm = load(p + "post_attention_layernorm.weight", h);
                layer.out = projection(p + "self_attn.o_proj.weight", h, queries);
                if (next->q4_projections) {
                    const size_t stride = ggml_row_size(GGML_TYPE_Q4_K, h);
                    auto* w = next->allocate<uint8_t>((queries + 2 * keys) * stride);
                    file.upload_q4_k(p + "self_attn.q_proj.weight", queries, h, w);
                    file.upload_q4_k(p + "self_attn.k_proj.weight", keys, h, w + queries * stride);
                    file.upload_q4_k(p + "self_attn.v_proj.weight", keys, h, w + (queries + keys) * stride);
                    layer.qkv = w;
                } else {
                    auto* w = next->allocate<uint16_t>((queries + 2 * keys) * h);
                    file.upload(p + "self_attn.q_proj.weight", {queries, h}, w);
                    file.upload(p + "self_attn.k_proj.weight", {keys, h}, w + queries * h);
                    file.upload(p + "self_attn.v_proj.weight", {keys, h}, w + (queries + keys) * h);
                    layer.qkv = w;
                }
                layer.attn_conv = {load(p + "attention_conv.base_kernel", 2, 2, h),
                                   projection(p + "attention_conv.kernel_projection.weight", shape.coeffs(), h)};
                layer.mlp_conv = {load(p + "mlp_conv.base_kernel", 2, 2, h),
                                  projection(p + "mlp_conv.kernel_projection.weight", shape.coeffs(), h)};
            }
            if (next->q4_ffn) {
                const size_t gate_bytes = width * ggml_row_size(GGML_TYPE_Q4_K, h);
                auto* w = next->allocate<uint8_t>(2 * gate_bytes);
                file.upload_q4_k(p + "mlp.gate_proj.weight", width, h, w);
                file.upload_q4_k(p + "mlp.up_proj.weight", width, h, w + gate_bytes);
                layer.gate_up = w;
                layer.down = load_q4(p + "mlp.down_proj.weight", h, width);
            } else {
                auto* w = next->allocate<uint16_t>(2 * width * h);
                file.upload(p + "mlp.gate_proj.weight", {width, h}, w);
                file.upload(p + "mlp.up_proj.weight", {width, h}, w + width * h);
                layer.gate_up = w;
                layer.down = load(p + "mlp.down_proj.weight", h, width);
            }
        }
        next->init(head, slots);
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
            next->init_vocabulary(rows);
            next->n_base = n_base;
            next->n_rows = (int) rows.size();
            next->kind.assign(vocab, State::kNone);
            for (size_t i = 0; i < draft_vocab.size(); ++i)
                next->kind[(size_t) draft_vocab[i]] = (int) i < n_base ? State::kBase : State::kAdded;
        }
        next->init_work(next->work, 1, B - 1, next->n_rows ? next->n_rows : vocab);
        if (slots > 0) next->init_batch(slots);
        state_ = std::move(next);
        qwada::log::info("qwada dflash2", "%s, %d layers, %d proposals, %d context cells, head rows %d (%d base), %.1f MiB allocated",
                         dmtp ? "DMTP Q4_K projections" : quant == 3 ? "Q4_K projections and codebooks" :
                         quant == 2 ? "Q4_K projections" :
                         quant == 1 ? "Q4_K FFN" : "BF16", taps, B - 1, dmtp ? state_->main().prefix->limit : W,
                         state_->n_rows ? state_->n_rows - context_rows : vocab,
                         state_->n_rows ? state_->n_base : vocab, state_->device_bytes / 1048576.0);
        return true;
    } catch (const std::exception& e) {
        err = std::string("DFlash2: ") + e.what();
        return false;
    }
}
}  // namespace qwada::core
