// src/models/mistral5/model.cpp - loads a Mistral 5 pack (adapted from Basalt): the dense weights to the card, the embedding
// to mapped host memory, the routed experts to RAM.
#include "models/mistral5/model.hpp"

#include "models/mistral5/session.hpp"
#include "qwada/log.hpp"
#include "qwada/platform/file.hpp"

#include <algorithm>

namespace qwada::models::mistral5 {
namespace {

constexpr const char* kArea = "qwada mistral5";
constexpr int kTypeF32 = 0, kTypeBF16 = 30, kTypeMxfp8 = 46;
constexpr uint64_t kStaging = 32ull << 20;
// The newest positions --kv-resident auto keeps in VRAM: a window picks nearly all of its rows among them.
constexpr int64_t kResidentAuto = 131072;
// VRAM the kernel modules and the windows' graphs take after the experts' copies.
constexpr int64_t kGraphRoom = 512ll << 20;

uint64_t mx8_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (uint64_t) (K / 128) * 132; }

}  // namespace

Mistral5Model::Mistral5Model() = default;

Mistral5Model::~Mistral5Model() {
    windows_.reset();
    for (void* p : dev_) cudaFree(p);
    if (embd_host_) cudaFreeHost(embd_host_);
    if (staging_) cudaFreeHost(staging_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

void* Mistral5Model::device_buf(uint64_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    dev_.push_back(p);
    return p;
}

// The named tensor on the card; null with `err` when it is not `bytes` of `type`.
const void* Mistral5Model::read(const std::string& name, int type, uint64_t bytes, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != type || t->bytes != bytes) {
        err = name + (t ? ": type " + std::to_string(t->type) + ", " + std::to_string(t->bytes) + " bytes, expected type " +
                              std::to_string(type) + ", " + std::to_string(bytes) + " bytes"
                        : " is missing");
        return nullptr;
    }
    auto* p = static_cast<uint8_t*>(device_buf(bytes));
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    for (uint64_t at = 0; at < bytes; at += kStaging) {
        const uint64_t n = std::min(kStaging, bytes - at);
        if (!platform::pread_all(fd_, staging_, n, t->offset + at) ||
            cudaMemcpy(p + at, staging_, n, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "reading " + name + " failed";
            return nullptr;
        }
        if (progress_) progress_->add(n);
    }
    weight_bytes_ += bytes;
    return p;
}

const float* Mistral5Model::small(const std::string& name, uint64_t floats, std::string& err) {
    return static_cast<const float*>(read(name, kTypeF32, floats * 4, err));
}

bool Mistral5Model::mx8(const std::string& name, int64_t rows, int64_t K, Mx8& m, std::string& err) {
    if (K % 128 || rows % 16) {
        err = name + ": an MXFP8 shape this engine does not run";
        return false;
    }
    m = {static_cast<const uint8_t*>(read(name, kTypeMxfp8, mx8_bytes(rows, K), err)), rows, K};
    return m.w != nullptr;
}

bool Mistral5Model::bf16(const std::string& name, int64_t rows, int64_t K, Bf16& m, std::string& err) {
    m = {static_cast<const uint16_t*>(read(name, kTypeBF16, (uint64_t) rows * K * 2, err)), rows, K};
    return m.w != nullptr;
}

bool Mistral5Model::ports(const std::string& b, const char* port, Ports& p, std::string& err) {
    const std::string n = b + port;
    return (p.read = small(n + "_read", kStreams, err)) && (p.write = small(n + "_write", kStreams, err)) &&
           (p.retain = small(n + "_retain", kStreams, err));
}

bool Mistral5Model::sdsa(const std::string& b, SdsaWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.head_dim;
    const int64_t kw_rows = ((int64_t) g.idx_dim + g.idx_heads + 15) / 16 * 16;
    return mx8(b + "attn_qkv", qd + 2 * g.head_dim, E, w.qkv, err) && mx8(b + "attn_out", E, qd, w.out, err) &&
           mx8(b + "idx_q", (int64_t) g.idx_heads * g.idx_dim, E, w.idx_q, err) && bf16(b + "idx_kw", kw_rows, E, w.idx_kw, err) &&
           (w.q_norm = small(b + "idx_q_norm", (uint64_t) E, err)) && (w.q_norm_b = small(b + "idx_q_norm_b", (uint64_t) E, err)) &&
           (w.k_norm = small(b + "idx_k_norm", (uint64_t) g.idx_dim, err)) &&
           (w.k_norm_b = small(b + "idx_k_norm_b", (uint64_t) g.idx_dim, err));
}

bool Mistral5Model::moe(const std::string& b, int layer, MoeWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, LT = g.n_latent;
    w.layer = layer;
    const TensorRef* up = pack_.find(b + "shexp_up");
    const int64_t sf = up && up->shape.size() == 2 ? (int64_t) up->shape[1] : 0;
    return (w.norm = small(b + "moe_norm", (uint64_t) E, err)) && (w.bias = small(b + "moe_router_bias", (uint64_t) g.n_expert, err)) &&
           (w.lat_norm = small(b + "moe_lat_norm", (uint64_t) LT, err)) && bf16(b + "moe_router", g.n_expert, E, w.router, err) &&
           bf16(b + "moe_lat_down", LT, E, w.lat_down, err) && bf16(b + "moe_lat_up", E, LT, w.lat_up, err) &&
           mx8(b + "shexp_up", sf, E, w.sh_up, err) && mx8(b + "shexp_down", E, sf, w.sh_down, err);
}

bool Mistral5Model::block(BlockWeights& w, int& n_gdp, int& n_sdsa, std::string& err) {
    const Geometry& g = pack_.geo;
    const GdpShape& gs = g.gdp;
    const int64_t E = g.n_embd;
    const std::string b = "blk." + std::to_string(w.b.layer) + ".";
    const auto S = [&](const char* n, uint64_t f) { return small(b + n, f, err); };
    if (w.b.kind == Kind::Mlp)
        return (w.ffn_norm = S("ffn_norm", (uint64_t) E)) && ports(b, "ffn", w.ffn, err) &&
               mx8(b + "ffn_up", g.n_ff, E, w.up, err) && mx8(b + "ffn_down", E, g.n_ff, w.down, err);
    if (!(w.attn_norm = S("attn_norm", (uint64_t) E)) || !ports(b, "attn", w.attn, err)) return false;
    if (w.b.kind == Kind::Gdp) {
        w.state = n_gdp++;
        GdpWeights& d = w.gdp;
        if (!mx8(b + "gdp_in", gs.conv_cols() + gs.out_cols(), E, d.in, err) || !mx8(b + "gdp_out", E, gs.out_cols(), d.out, err) ||
            !bf16(b + "gdp_ab", (int64_t) gs.heads * (1 + gs.n), E, d.ab, err) ||
            !(d.conv = S("gdp_conv", (uint64_t) gs.conv_cols() * gs.conv)) || !(d.a_log = S("gdp_a_log", (uint64_t) gs.heads)) ||
            !(d.dt_bias = S("gdp_dt_bias", (uint64_t) gs.heads)) || !(d.norm = S("gdp_norm", (uint64_t) gs.out_cols())))
            return false;
    } else {
        w.state = n_sdsa++;
        if (!sdsa(b, w.sdsa, err)) return false;
    }
    return w.b.moe < 0 || ((w.ffn_norm = S("ffn_norm", (uint64_t) E)) && ports(b, "ffn", w.ffn, err) &&
                           (w.moe.read = S("moe_read", kStreams)) && moe(b, w.b.moe, w.moe, err));
}

// `bytes`: what the tensors on the card add up to.
bool Mistral5Model::dense(bool draft, uint64_t bytes, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, V = g.n_vocab;
    const TensorRef* t = pack_.find("token_embd");
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) V * E * 2) {
        err = "token_embd is not BF16 [n_vocab][n_embd]";
        return false;
    }
    void* dev = nullptr;
    if (cudaHostAlloc((void**) &embd_host_, t->bytes, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&dev, embd_host_, 0) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot pin the token embedding";
        return false;
    }
    embd_dev_ = static_cast<const uint16_t*>(dev);
    core::LoadProgress embd("ram", t->bytes);
    for (uint64_t at = 0; at < t->bytes; at += kStaging) {
        const uint64_t n = std::min(kStaging, t->bytes - at);
        if (!platform::pread_all(fd_, reinterpret_cast<uint8_t*>(embd_host_) + at, n, t->offset + at)) {
            err = "reading token_embd failed";
            return false;
        }
        embd.add(n);
    }
    embd.finish();
    int device = 0;
    cudaGetDevice(&device);
    core::LoadProgress card(core::LoadProgress::cuda(device), bytes);
    progress_ = &card;
    struct Done {
        core::LoadProgress*& p;
        ~Done() { p = nullptr; }
    } reset{progress_};
    if (!mx8("output", V, E, head_, err) || !(output_norm_ = small("output_norm", (uint64_t) E, err)) ||
        !(readout_ = small("readout", kStreams, err)))
        return false;
    blocks_.assign(g.blocks.size(), BlockWeights{});
    int n_gdp = 0, n_sdsa = 0;
    for (size_t i = 0; i < blocks_.size(); ++i) {
        blocks_[i].b = g.blocks[i];
        if (!block(blocks_[i], n_gdp, n_sdsa, err)) return false;
    }
    if (!draft) {
        card.finish();
        return true;
    }
    const auto S = [&](const char* n) { return small(std::string("mtp.") + n, (uint64_t) E, err); };
    const bool ok = (mtp_.enorm = S("enorm")) && (mtp_.hnorm = S("hnorm")) && (mtp_.norm = S("norm")) && (mtp_.attn_norm = S("attn_norm")) &&
           (mtp_.ffn_norm = S("ffn_norm")) && mx8("mtp.eh_proj", E, 2 * E, mtp_.eh, err) && sdsa("mtp.", mtp_.sdsa, err) &&
           moe("mtp.", g.n_moe, mtp_.moe, err);
    if (ok) card.finish();
    return ok;
}

model::Result Mistral5Model::load(const model::LoadRequest& req) {
    std::string err;
    const auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "mistral5: " + e}; };
    if (req.paths.empty()) return fail("no model path");
    if (!req.peer_devices.empty()) return fail("runs on one card");
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return fail(err);
    const Geometry& g = pack_.geo;
    kv_ = req.kv == "int8" ? KvFmt::Int8 : KvFmt::Fp8;
    kv_resident_ = req.kv_resident, kv_ram_mib_ = req.kv_ram_mib;
    window_ = std::clamp(req.spec, 1, kRows);
    if (req.draft && g.mtp_layers > 0) {
        drafts_ = std::min({req.spec - 1, g.mtp_depth, kMaxDrafts});
        window_ = drafts_ + 1;
    } else {
        pack_.experts.resize((size_t) g.n_moe);   // the pack's last layer is the drafter's
    }
    ctx_ = req.max_context;
    if (ctx_ < 1024 || (g.context_length > 0 && ctx_ > g.context_length))
        return fail("--max-context " + std::to_string(ctx_) + " is outside 1024.." + std::to_string(g.context_length));
    desc_.arch = "mistral5";
    desc_.n_layers = (int64_t) g.blocks.size();
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = 1;
    desc_.context_length = g.context_length;
    for (const ExpertLayer& e : pack_.experts) {
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return fail("cannot open " + path);
    if (cudaHostAlloc((void**) &staging_, kStaging, cudaHostAllocDefault) != cudaSuccess) return fail("cannot pin the staging");
    ExpertOptions o;
    o.pool_workers = req.pool_workers;
    o.pool_affinity = req.pool_affinity_given ? req.pool_affinity : kernels::cpu::PoolAffinity::All;
    o.profile = req.expert_profile;
    o.slots = req.expert_cache;
    o.frozen = req.diag_tier_frozen;
    o.elastic = core::vmm::supported();
    o.reserve_bytes = kGraphRoom + ((int64_t) req.vram_reserve_mib << 20);
    uint64_t card = 0, host = 0, image = 0, experts = 0;
    for (const auto& [name, t] : pack_.tensors) {
        if (name == "token_embd") host += t.bytes;
        else if (name.starts_with("v.")) image += t.bytes;
        else if (drafts_ > 0 || !name.starts_with("mtp.")) card += t.bytes;
    }
    if (req.vision) host += image;
    for (const ExpertLayer& e : pack_.experts) experts += e.blob_bytes * (uint64_t) g.n_expert;
    int device = 0;
    size_t free_b = 0, total_b = 0;
    cudaGetDevice(&device);
    cudaMemGetInfo(&free_b, &total_b);
    core::LoadProgress::announce_total(card + host + experts);
    core::LoadProgress::plan(core::LoadProgress::cuda(device), card);
    core::LoadProgress::plan("ram", host + experts);
    // the most the experts' copies can take; place() knows the number
    core::LoadProgress::plan(core::LoadProgress::cuda(device),
                             std::min(experts, (uint64_t) std::max<int64_t>(0, (int64_t) free_b - (int64_t) card - o.reserve_bytes)), true);
    if (!dense(drafts_ > 0, card, err)) return fail(err);
    if (req.vision) {
        if (g.v_layers < 1) return fail("the pack has no image encoder");
        core::LoadProgress progress("ram", image);
        if (!encoder_.load(pack_, fd_, req.vision_max_tokens, progress, err)) return fail(err);
        progress.finish();
        log::info(kArea, "image encoder: %.2f GiB in pinned RAM", (double) encoder_.weight_bytes() / 1073741824.0);
    }
    cudaFreeHost(staging_);
    staging_ = nullptr;
    log::info(kArea, "dense weights: %.2f GiB in VRAM, embedding %.2f GiB in RAM", (double) weight_bytes_ / 1073741824.0,
              (double) g.n_vocab * g.n_embd * 2 / 1073741824.0);

    if (!experts_.load(path, pack_, o, err)) return fail(err);
    windows_ = std::make_unique<Windows>(*this);
    if (!windows_->init(req.sessions, err)) return fail(err);
    log::info(kArea, "context %lld, %s KV, drafts %d", (long long) ctx_, kv_ == KvFmt::Fp8 ? "fp8" : "int8", drafts_);
    return {};
}

int64_t Mistral5Model::kv_resident() const { return kv_resident_ < 0 ? kResidentAuto : kv_resident_; }

uint64_t Mistral5Model::kv_ram(uint64_t all) const {
    if (kv_resident_ == 0) return 0;
    return kv_ram_mib_ > 0 ? std::min(all, (uint64_t) kv_ram_mib_ << 20) : all;
}

bool Mistral5Model::place_experts(std::string& err) const { return experts_.place(drafts_ > 0 ? pack_.geo.n_moe : -1, err); }

model::Result Mistral5Model::make_session(std::unique_ptr<model::ModelSession>& out) {
    auto s = std::make_unique<Session>(*this);
    std::string err;
    if (!s->init(err)) return {model::Status::Error, "mistral5: " + err};
    out = std::move(s);
    return {};
}

int Mistral5Model::window_rows() const { return kRows; }

model::Result Mistral5Model::decode_windows(model::ModelSession* const* s, const model::DecodeRequest* r, int n) {
    bool joint = n > 1;
    for (int i = 0; i < n; ++i) joint = joint && !r[i].logits && (r[i].row_tokens || (r[i].n_tokens == 1 && r[i].next_token));
    if (!joint) return LoadedModel::decode_windows(s, r, n);
    std::vector<Session*> own;
    for (int i = 0; i < n; ++i) own.push_back(static_cast<Session*>(s[i]));
    return Session::decode_joint(own.data(), r, n);
}

// What prompts share is the copies of the experts off the card. With most of them on it a read costs by its rows, and the
// earlier prompts would only wait for the later ones.
int Mistral5Model::joint_rows() const {
    const int64_t halves = (int64_t) pack_.geo.n_moe * pack_.geo.n_expert * Experts::kParts;
    return experts_.has_cpu() && experts_.slots() * 2 < halves ? PromptPath::kMaxChosen : 0;
}

model::Result Mistral5Model::prefill_joint(model::ModelSession* const* s, const model::PrefillRequest* r, int n) {
    std::vector<Session*> own;
    for (int i = 0; i < n; ++i) own.push_back(static_cast<Session*>(s[i]));
    return Session::read_joint(own.data(), r, n);
}

model::Result Mistral5Model::draft_begin(model::ModelSession* const* s, const int32_t* anchors, const int64_t* pos, int n) {
    std::vector<Session*> own;
    for (int i = 0; i < n; ++i) own.push_back(static_cast<Session*>(s[i]));
    return n > 0 ? Session::draft_joint(own.data(), anchors, pos, n) : model::Result{};
}

}  // namespace qwada::models::mistral5
