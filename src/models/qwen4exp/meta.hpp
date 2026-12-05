// src/models/qwen4exp/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <string>

namespace basalt::models::qwen4exp {

/// The index of the built shape a geometry's widths make, or -1 when they are none of them.
inline int shape_of(const core::ModelGeometry& g) {
    for (int i = 0; i < kShapeCount; ++i) {
        const Shape& s = kShapes[i];
        if (s.embd == g.n_embd && s.heads == g.n_head && s.gdn_v == g.ssm_v_heads && s.idx_dim == g.idx_key_dim &&
            s.ff == g.n_ff && s.lr == g.hc_lr && s.ple_dim == g.ple_dim)
            return i;
    }
    return -1;
}

/// Makes the geometry's shape the one the kernels and planners run on (after `geometry_from_meta` accepted it).
inline void select_shape(const core::ModelGeometry& g) {
    if (const int i = shape_of(g); i >= 0) active_shape_index_ref() = i;
}

/// The geometry a pack's metadata states.  The layer count (less its draft layers), the expert count and the top-k are the
/// pack's own; the widths that make a shape (hidden size, attention heads, GDN value heads, indexer width, expert width,
/// hyper-connection rank, n-gram row width) must be one of the built shapes together; every other width is a kernel contract, so a pack
/// whose metadata names another one is refused here with the key and the width the kernels are built for.  A key the pack
/// leaves out keeps Flash-Next's value.
template <class Meta>   // a GgufFile, or anything with `const MetaValue* get(const char*) const`
inline std::string geometry_from_meta(const Meta& g, core::ModelGeometry& out) {
    const core::ModelGeometry built;
    out = built;
    struct Field {
        const char* key;
        int64_t* into;
        int64_t builtin;
        bool free;                     // the pack's own, or part of the shape (checked together below)
    };
    const Field fields[] = {
        {"qwen4exp.block_count", &out.n_layers, built.n_layers, true},
        {"qwen4exp.expert_count", &out.n_expert, built.n_expert, true},
        {"qwen4exp.embedding_length", &out.n_embd, built.n_embd, true},
        {"qwen4exp.attention.head_count", &out.n_head, built.n_head, true},
        {"qwen4exp.attention.head_count_kv", &out.n_head_kv, built.n_head_kv, false},
        {"qwen4exp.attention.key_length", &out.head_dim, built.head_dim, false},
        {"qwen4exp.full_attention_interval", &out.qsa_interval, built.qsa_interval, false},
        {"qwen4exp.ssm.state_size", &out.ssm_state_size, built.ssm_state_size, false},
        {"qwen4exp.ssm.group_count", &out.ssm_k_heads, built.ssm_k_heads, false},
        {"qwen4exp.ssm.time_step_rank", &out.ssm_v_heads, built.ssm_v_heads, true},
        {"qwen4exp.ssm.conv_kernel", &out.ssm_d_conv, built.ssm_d_conv, false},
        {"qwen4exp.attention.indexer.head_count", &out.idx_q_heads, built.idx_q_heads, false},
        {"qwen4exp.attention.indexer.key_length", &out.idx_key_dim, built.idx_key_dim, true},
        {"qwen4exp.attention.indexer.top_k", &out.idx_top_k, built.idx_top_k, false},
        {"qwen4exp.rope.dimension_count", &out.n_rot, built.n_rot, false},
        {"qwen4exp.hyper_connection.count", &out.hc, built.hc, false},
        {"qwen4exp.hyper_connection.low_rank", &out.hc_lr, built.hc_lr, true},
        {"qwen4exp.expert_feed_forward_length", &out.n_ff, built.n_ff, true},
        {"qwen4exp.expert_used_count", &out.n_expert_used, built.n_expert_used, true},
        {"qwen4exp.embedding_length_per_layer_input", &out.ple_dim, built.ple_dim, true},
        {"qwen4exp.ple.eos_token_id", &out.ple_eos, built.ple_eos, false},
    };
    std::string refused;
    const auto refuse = [&](const std::string& why) { refused += (refused.empty() ? "" : "; ") + why; };
    for (const Field& f : fields) {
        const MetaValue* v = g.get(f.key);
        if (!v) continue;
        *f.into = (int64_t) v->u;
        if (!f.free && *f.into != f.builtin)
            refuse(std::string(f.key) + " = " + std::to_string(*f.into) + ", the kernels are built for " + std::to_string(f.builtin));
    }
    // llama.cpp counts the draft layers in block_count; they are the drafter's, not the model's
    if (const MetaValue* v = g.get("qwen4exp.nextn_predict_layers")) out.n_layers -= (int64_t) v->u;
    if (shape_of(out) < 0) {
        const auto widths = [](int64_t e, int64_t h, int64_t v, int64_t i, int64_t f, int64_t r, int64_t p) {
            std::string s = "(";
            for (int64_t x : {e, h, v, i, f, r, p}) s += (s.size() > 1 ? ", " : "") + std::to_string(x);
            return s + ")";
        };
        std::string built_in;
        for (const Shape& s : kShapes)
            built_in += (built_in.empty() ? "" : ", ") + widths(s.embd, s.heads, s.gdn_v, s.idx_dim, s.ff, s.lr, s.ple_dim);
        refuse("the widths (hidden, heads, GDN value heads, indexer, expert, hyper-connection rank, n-gram row) " +
               widths(out.n_embd, out.n_head, out.ssm_v_heads, out.idx_key_dim, out.n_ff, out.hc_lr, out.ple_dim) +
               " are none of the built shapes: " + built_in);
    }
    if (const MetaValue* v = g.get("qwen4exp.attention.compress_ratios")) {
        for (const MetaValue& r : v->items)
            if (r.u != 0) {
                out.idx_block = (int64_t) r.u;
                break;
            }
        if (out.idx_block != built.idx_block)
            refuse("qwen4exp.attention.compress_ratios = " + std::to_string(out.idx_block) + ", the kernels are built for " +
                   std::to_string(built.idx_block));
    }
    if (const MetaValue* v = g.get("qwen4exp.ple.layers")) {
        if (v->items.size() != 1 || v->items[0].u != (uint64_t) built.ple_layer)
            refuse("qwen4exp.ple.layers must name layer " + std::to_string(built.ple_layer) + " alone");
    }
    out.ssm_conv_channels = 2 * out.ssm_state_size * out.ssm_k_heads + out.ssm_state_size * out.ssm_v_heads;
    out.ssm_value_dim = out.ssm_state_size * out.ssm_v_heads;
    if (const MetaValue* v = g.get("qwen4exp.expert_shared_feed_forward_length"); v && (int64_t) v->u != out.n_ff)
        refuse("qwen4exp.expert_shared_feed_forward_length = " + std::to_string(v->u) + ", it must equal the routed experts' width " +
               std::to_string(out.n_ff));
    // the per-token expert buffers (the peers' entries, the hit scratch) hold up to 10 picks
    if (out.n_expert_used < 1 || out.n_expert_used > 10 || out.n_expert_used > out.n_expert)
        refuse("qwen4exp.expert_used_count = " + std::to_string(out.n_expert_used) + ", the engine picks 1 to 10 of the layer's " +
               std::to_string(out.n_expert) + " experts");
    if (out.n_layers <= 0 || out.n_layers % out.qsa_interval != 0)
        refuse("the layer count " + std::to_string(out.n_layers) + " is not whole groups of " + std::to_string(out.qsa_interval));
    return refused;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != "qwen4exp") return "architecture is '" + arch->s + "', this adapter requires 'qwen4exp'";
    for (const char* key : {"qwen4exp.block_count", "qwen4exp.embedding_length", "qwen4exp.attention.head_count",
                            "qwen4exp.attention.head_count_kv", "qwen4exp.expert_count", "qwen4exp.expert_used_count"})
        if (!g.get(key)) return std::string("missing ") + key;
    core::ModelGeometry geometry;
    return geometry_from_meta(g, geometry);
}

/// The model a pack's shape makes it; empty for widths of no built shape.
inline std::string model_name_meta(const GgufFile& g) {
    static constexpr const char* names[] = {"Qwen3.8-Flash-Next", "Qwen4-35B-A3B"};
    static_assert(sizeof names / sizeof names[0] == kShapeCount, "a name per built shape");
    core::ModelGeometry geometry;
    geometry_from_meta(g, geometry);
    const int i = shape_of(geometry);
    return i >= 0 ? names[i] : std::string();
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    core::ModelGeometry geometry;
    geometry_from_meta(g, geometry);
    model::ModelDesc d;
    d.arch = "qwen4exp";
    d.n_layers = geometry.n_layers;
    d.n_embd = geometry.n_embd;
    d.n_expert = geometry.n_expert;
    d.n_expert_used = geometry.n_expert_used;
    d.n_ff_exp = geometry.n_ff;
    d.n_vocab = 248320;
    return d;
}

}  // namespace basalt::models::qwen4exp
