// src/models/mistral5/model.hpp - a loaded Mistral 5 pack: the dense weights in VRAM (MXFP8 products; the routers, latent
// projections and small products BF16), the token embedding in mapped host memory and the routed experts (experts.hpp).
// Adapted from Basalt.
#pragma once

#include "models/mistral5/experts.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/vision.hpp"
#include "qwada/core/load_progress.hpp"
#include "qwada/model/adapter.hpp"
#include "qwada/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace qwada::models::mistral5 {

constexpr int kMaxDrafts = 3;   ///< drafts after an anchor at most (the pack's depth caps it)

/// An MXFP8 matrix [rows][K] on the card.
struct Mx8 {
    const uint8_t* w = nullptr;
    int64_t rows = 0, K = 0;
};
/// A BF16 matrix [rows][K] on the card.
struct Bf16 {
    const uint16_t* w = nullptr;
    int64_t rows = 0, K = 0;
};
/// A block's port on the residual streams: its read, write and retention logits (kStreams each).
struct Ports {
    const float *read = nullptr, *write = nullptr, *retain = nullptr;
};

struct SdsaWeights {
    Mx8 qkv, out, idx_q;
    Bf16 idx_kw;   ///< the indexer's key projection (kIdxDim rows), its head weights, zero rows to a multiple of 16
    const float *q_norm = nullptr, *q_norm_b = nullptr, *k_norm = nullptr, *k_norm_b = nullptr;
};
struct GdpWeights {
    Mx8 in, out;
    Bf16 ab;       ///< the decay inputs (heads) and the steps' betas (heads x n)
    const float *conv = nullptr, *a_log = nullptr, *dt_bias = nullptr, *norm = nullptr;
};
struct MoeWeights {
    int layer = -1;   ///< the experts' layer
    const float *read = nullptr, *norm = nullptr, *bias = nullptr, *lat_norm = nullptr;
    Bf16 router, lat_down, lat_up;
    Mx8 sh_up, sh_down;
};
struct BlockWeights {
    Block b;
    int state = -1;   ///< the DeltaProduct's state index, or the sparse attention's cache index
    const float *attn_norm = nullptr, *ffn_norm = nullptr;
    Ports attn, ffn;
    GdpWeights gdp;
    SdsaWeights sdsa;
    Mx8 up, down;     ///< a dense MLP block's
    MoeWeights moe;   ///< layer -1: none
};
/// The MTP block: its input projection of [rms(embedding) | rms(hidden)], a sparse attention with BF16 caches, the routed
/// and shared experts, and its final norm before the model's head.
struct MtpWeights {
    const float *enorm = nullptr, *hnorm = nullptr, *norm = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr;
    Mx8 eh;
    SdsaWeights sdsa;
    MoeWeights moe;
};

class Windows;

class Mistral5Model final : public model::LoadedModel {
public:
    Mistral5Model();
    ~Mistral5Model() override;
    model::Result load(const model::LoadRequest& req);
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }
    model::Result make_session(std::unique_ptr<model::ModelSession>& out) override;
    int window_rows() const override;
    model::Result decode_windows(model::ModelSession* const* s, const model::DecodeRequest* r, int n) override;
    int joint_rows() const override;
    model::Result prefill_joint(model::ModelSession* const* s, const model::PrefillRequest* r, int n) override;
    model::Result draft_begin(model::ModelSession* const* s, const int32_t* anchors, const int64_t* pos, int n) override;

    const Geometry& geo() const { return pack_.geo; }
    const std::vector<BlockWeights>& blocks() const { return blocks_; }
    const MtpWeights* mtp() const { return drafts_ > 0 ? &mtp_ : nullptr; }
    const uint16_t* embedding() const { return embd_dev_; }
    const uint16_t* embedding_host() const { return embd_host_; }
    const ImageEncoder& encoder() const { return encoder_; }   ///< loaded with --vision
    const Mx8& head() const { return head_; }
    const float* readout() const { return readout_; }
    const float* output_norm() const { return output_norm_; }
    KvFmt kv_fmt() const { return kv_; }
    /// A conversation's newest positions that stay in VRAM, and the pinned RAM for the other rows (`all`: every slot's; 0: none).
    int64_t kv_resident() const;
    uint64_t kv_ram(uint64_t all) const;
    int drafts() const { return drafts_; }   ///< the MTP's drafts after an anchor (0: no drafting)
    int window() const { return window_; }   ///< the rows a decode window may hold
    Experts& experts() const { return experts_; }
    /// The experts' VRAM copies, taken once every session holds its own memory.
    bool place_experts(std::string& err) const;
    /// The sessions' windows and memory: one stream, so no slot's work runs beside another's on the shared buffers.
    Windows& windows() const { return *windows_; }

private:
    void* device_buf(uint64_t bytes);
    const void* read(const std::string& name, int type, uint64_t bytes, std::string& err);
    const float* small(const std::string& name, uint64_t floats, std::string& err);
    bool mx8(const std::string& name, int64_t rows, int64_t K, Mx8& m, std::string& err);
    bool bf16(const std::string& name, int64_t rows, int64_t K, Bf16& m, std::string& err);
    bool ports(const std::string& b, const char* port, Ports& p, std::string& err);
    bool sdsa(const std::string& b, SdsaWeights& w, std::string& err);
    bool moe(const std::string& b, int layer, MoeWeights& w, std::string& err);
    bool block(BlockWeights& w, int& n_gdp, int& n_sdsa, std::string& err);
    bool dense(bool draft, uint64_t bytes, std::string& err);

    Pack pack_;
    model::ModelDesc desc_;
    std::vector<BlockWeights> blocks_;
    MtpWeights mtp_;
    int drafts_ = 0, window_ = 1;
    std::vector<void*> dev_;
    uint16_t* embd_host_ = nullptr;
    const uint16_t* embd_dev_ = nullptr;
    Mx8 head_;
    const float *readout_ = nullptr, *output_norm_ = nullptr;
    uint64_t weight_bytes_ = 0;
    KvFmt kv_ = KvFmt::Fp8;
    int64_t kv_resident_ = 0, kv_ram_mib_ = 0;
    int64_t ctx_ = 0;
    int fd_ = -1;
    uint8_t* staging_ = nullptr;   // pinned, while the weights load
    core::LoadProgress* progress_ = nullptr;   // what read() counts, while the weights load
    mutable Experts experts_;
    ImageEncoder encoder_;
    std::unique_ptr<Windows> windows_;
};

}  // namespace qwada::models::mistral5
