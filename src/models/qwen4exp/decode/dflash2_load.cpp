#include "dflash2_state.hpp"

#include "qwada/core/model_file.hpp"
#include "qwada/log.hpp"
#include "qwada/platform/mapped_file.hpp"

#include <cstring>
#include <initializer_list>
#include <string_view>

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

void check_config(const std::string& path) {
    const auto file = map(path);
    require(file.size() < 1u << 20, "invalid DFlash2 configuration size");
    const Json cfg = json(file.data(), (size_t) file.size());
    const Json& arch = member(cfg, "architectures");
    require(arch.type == Json::Type::Array && arch.items.size() == 1 && arch.items[0].s == "DFlash2DraftModel",
            "expected DFlash2DraftModel");
    integer(cfg, "hidden_size", H);
    integer(cfg, "intermediate_size", ff);
    integer(cfg, "num_hidden_layers", taps);
    integer(cfg, "num_attention_heads", heads);
    integer(cfg, "num_key_value_heads", kv_heads);
    integer(cfg, "head_dim", dim);
    integer(cfg, "sliding_window", W);
    integer(cfg, "vocab_size", vocab);
    require(member(cfg, "is_causal").b && member(cfg, "use_sliding_window").b &&
            member(cfg, "rope_is_neox_style").b && member(cfg, "rope_theta").num() == 10000000 &&
            member(cfg, "rms_norm_eps").num() == 1e-6 && !member(cfg, "attention_bias").b &&
            !member(cfg, "attention_sink_bias").b && !member(cfg, "has_embed_tokens").b &&
            !member(cfg, "use_gemma_norm").b && member(cfg, "hidden_act").s == "silu", "unsupported layer configuration");
    const Json& detail = member(cfg, "dflash_config");
    integer(detail, "block_size", B);
    integer(detail, "conv_kernel_size", 2);
    integer(detail, "conv_group_size", 16);
    integer(detail, "selector_rank", rank);
    integer(detail, "selector_top_k", top_k);
    integer(detail, "mask_token_id", mask);
    require(member(detail, "attention_mode").s == "gqa" && member(detail, "output_multiplier").num() == 1 &&
            member(detail, "final_logit_softcapping").type == Json::Type::Null, "unsupported selector configuration");
    const Json& ids = member(detail, "target_layer_ids");
    require(ids.type == Json::Type::Array && ids.items.size() == taps, "unsupported tap count");
    for (int i = 0; i < taps; ++i)
        require(ids.items[i].i64() == DFlash2::capture_layers[i] - 1, "unexpected Qwen4 tap layer");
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
    void upload(const std::string& name, std::initializer_list<int> shape, uint16_t* dst) const {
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
        check(cudaMemcpy(dst, file.data() + start + lo, count * 2, cudaMemcpyHostToDevice));
    }
    qwada::platform::MappedFile file;
    Json index;
    uint64_t start = 0;
};
}  // namespace

bool DFlash2::load(const std::string& directory, const NativeHead& head, int64_t n_vocab, std::string& err) {
    using namespace dflash2;
    try {
        require(n_vocab == vocab, "unsupported target vocabulary");
        check_config(directory + "/config.json");
        const TensorFile file(directory + "/model.safetensors");
        auto next = std::make_unique<State>();
        auto load = [&]<typename... Dims>(const std::string& name, Dims... dim) {
            auto* dst = next->allocate<uint16_t>((size_t{1} * ... * dim));
            file.upload(name, {dim...}, dst);
            return dst;
        };
        next->fc = load("fc.weight", H, taps * H);
        next->hidden_norm = load("hidden_norm.weight", H);
        next->final_norm = load("norm.weight", H);
        next->selector = load("candidate_selector.hidden_projection.weight", rank, H);
        next->predecessor = load("candidate_selector.predecessor_codebook", vocab, rank);
        next->successor = load("candidate_selector.successor_codebook", vocab, rank);
        for (int i = 0; i < taps; ++i) {
            auto& layer = next->layers[i];
            const std::string p = "layers." + std::to_string(i) + ".";
            layer.input_norm = load(p + "input_layernorm.weight", H);
            layer.post_attn_norm = load(p + "post_attention_layernorm.weight", H);
            layer.q_norm = load(p + "self_attn.q_norm.weight", dim);
            layer.k_norm = load(p + "self_attn.k_norm.weight", dim);
            layer.out = load(p + "self_attn.o_proj.weight", H, H);
            layer.qkv = next->allocate<uint16_t>((H + 2 * kv) * H);
            file.upload(p + "self_attn.q_proj.weight", {H, H}, layer.qkv);
            file.upload(p + "self_attn.k_proj.weight", {kv, H}, layer.qkv + H * H);
            file.upload(p + "self_attn.v_proj.weight", {kv, H}, layer.qkv + (H + kv) * H);
            layer.gate_up = next->allocate<uint16_t>(2 * ff * H);
            file.upload(p + "mlp.gate_proj.weight", {ff, H}, layer.gate_up);
            file.upload(p + "mlp.up_proj.weight", {ff, H}, layer.gate_up + ff * H);
            layer.down = load(p + "mlp.down_proj.weight", H, ff);
            layer.attn_conv = {load(p + "attention_conv.base_kernel", 2, 2, H),
                               load(p + "attention_conv.kernel_projection.weight", conv_coeffs, H)};
            layer.mlp_conv = {load(p + "mlp_conv.base_kernel", 2, 2, H),
                              load(p + "mlp_conv.kernel_projection.weight", conv_coeffs, H)};
            layer.context_k = next->allocate<uint16_t>(W * kv);
            layer.context_v = next->allocate<uint16_t>(W * kv);
        }
        next->init(head);
        state_ = std::move(next);
        qwada::log::info("qwada dflash2", "BF16 drafter, %d layers, %d proposals, %d context cells", taps, B - 1, W);
        return true;
    } catch (const std::exception& e) {
        err = std::string("DFlash2: ") + e.what();
        return false;
    }
}
}  // namespace qwada::core
