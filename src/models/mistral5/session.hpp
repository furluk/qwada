// src/models/mistral5/session.hpp - one conversation of Mistral 5: its caches (each sparse attention layer's rows by
// position, the MTP block's), the DeltaProduct layers' states, and the forward of a decode window replayed from a CUDA graph
// per window shape. Adapted from Basalt.
//
// A row's result does not depend on the other rows of its call. A window does not write the DeltaProduct states: it reads the
// kept state and leaves its own after its last row beside it, with its rows' inputs; the next call, whose position says how
// many rows were kept, moves the kept state on by those rows (settle).
#pragma once

#include "models/mistral5/draft_vocab.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt.hpp"
#include "qwada/core/graph.hpp"
#include "qwada/kernels/sampler.hpp"

#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace qwada::models::mistral5 {

constexpr int kStage = 4;   ///< pinned staging slots for a call's tokens and positions

/// The forward's scratch for `R` rows.
struct Work {
    int R = 0;
    float *streams = nullptr;                                   // [R][kStreams][E]
    float *xa = nullptr, *xr = nullptr, *xf = nullptr;          // the mixer's, the routed experts' and the shared expert's input
    float *upd = nullptr, *routed = nullptr, *hn = nullptr;     // [R][E]
    float *proj = nullptr;                                      // [R][the widest input projection]
    float *go = nullptr, *gn = nullptr;                         // [R][gdp out]
    float *xln = nullptr, *iq = nullptr, *kw = nullptr, *qf = nullptr, *qw = nullptr;
    float *ffh = nullptr;
    void* xq = nullptr;                                         // q8_1 rows of the widest product input
    float *rlog = nullptr, *rw = nullptr, *lat = nullptr, *latn = nullptr, *ex_rows = nullptr;
    int32_t* ids = nullptr;
    void* exq = nullptr;
    unsigned long long* ex_ptr = nullptr;
    int32_t *ex_start = nullptr, *ex_ng = nullptr, *ex_dst = nullptr, *ex_tok = nullptr;
    void* ex_scr = nullptr;
    float* scores = nullptr;                                    // [R][context]
    int32_t* sel = nullptr;                                     // [R][top_k]
    void* attn_scr = nullptr;
    void* top_scr = nullptr;
    int32_t* io = nullptr;                                      // tokens [R], positions [R]
};

/// What the sessions share: the streams, a window's scratch and the drafter's.
struct Shared {
    cudaStream_t stream = nullptr;
    /// A block's routed experts run here beside its mixer and shared expert: forked after the block's reads, joined before
    /// their merge.
    cudaStream_t side = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr;
    Work w;
    // the drafter's chain, one row
    Work dw;
    float *hin = nullptr, *cat = nullptr, *x = nullptr, *res = nullptr, *logits = nullptr;
    void* pick_scr = nullptr;
    DraftVocab vocab;
    void* block = nullptr;   // the scratch's memory
    std::unique_ptr<PromptPath> prompt;
    ~Shared();
    bool init(const Mistral5Model& m, std::string& err);
};

class Session final : public model::ModelSession {
public:
    explicit Session(const Mistral5Model& m) : m_(m), g_(m.geo()), sh_(m.shared()) {}
    ~Session() override;
    bool init(std::string& err);

    model::Result prepare() override;
    int max_window() const override { return m_.window(); }
    std::string info_words() const override;
    ExpertCounts expert_counts() const override;

    // session_decode.cpp
    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const float* bias, int32_t& token) override;
    model::Result copy_logits(float* out) override;

    // session_prompt.cpp
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    void end_prompt() override;

    // session_state.cpp
    size_t running_bytes() const override;
    model::Result save_running(uint8_t* host, int64_t pos) override;
    model::Result restore_running(const uint8_t* host, int64_t pos) override;
    size_t cells_bytes(int64_t positions) const override { return (size_t) positions * (size_t) cs_; }
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    /// Even a short read costs more than the file: it runs as decode windows, or copies in the experts off the card.
    int64_t disk_min_tokens() const override { return 512; }

    // session_mtp.cpp
    model::Result draft_begin(int32_t anchor, int64_t pos) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n) override;

private:
    /// Launch sequences by their shape: the first run goes direct, the second is captured.
    struct Graphs {
        std::map<uint64_t, std::vector<core::CapturedGraph>> parts;
        std::set<uint64_t> direct;
    };

    static model::Result fail(const std::string& why) { return {model::Status::Error, "mistral5: " + why}; }
    bool check(std::string& err);
    /// The last window's first `pos - win_pos_` rows into the kept states, and the MTP block's caches of the positions whose
    /// next token is now known.
    bool settle(int64_t pos, std::string& err);
    void settle_rows(int n, int known, const float* h);
    int64_t keys_of(int64_t last) const;
    /// Runs `launches` (launches on cur_ only) through its graphs. It may call its argument to end one graph and begin the
    /// next: the first runs while the rest is being submitted.
    bool run(Graphs& g, uint64_t key, const std::function<void(const std::function<void()>&)>& launches, std::string& err);

    // session_prompt.cpp
    bool read_passes(const model::PrefillRequest& r, bool& stopped, std::string& err);
    bool read_windows(const model::PrefillRequest& r, bool& stopped, std::string& err);

    // session_forward.cpp: launches on cur_
    void stage(Work& w, const int32_t* tokens, int rows, int64_t pos0);
    bool forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err);
    void window(int rows, int head, int64_t keys, const std::function<void()>& cut);
    void quantize(const float* x, void* xq, int64_t K, int rows);
    void mx8(Work& w, const Mx8& m, const float* x, int rows, float* y, bool quantized = false);
    void bf16(const Bf16& m, const float* x, int rows, float* y, int64_t ld_y);
    void gdp(Work& w, const BlockWeights& b, int rows);
    void sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos, bool keys_only,
                   bool quantized);
    void sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos, int64_t keys,
              float* out, bool quantized);
    void moe_route(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring);
    void moe_own(Work& w, const MoeWeights& mw, int rows);
    void moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out);
    void shared_expert(Work& w, const Mx8& up, const Mx8& down, const float* x, int rows, float* out, bool quantized);
    const int32_t* draw(const model::DecodeRequest& r, int t0, int rows, std::string& err);

    // session_mtp.cpp
    void mtp_history(int rows, const float* h);
    void draft_chain(int n, int64_t keys);

    const Mistral5Model& m_;
    const Geometry& g_;
    Shared& sh_;
    cudaStream_t stream_ = nullptr, cur_ = nullptr;
    void *own_ = nullptr, *cells_mem_ = nullptr, *pinned_ = nullptr;
    uint8_t* cells_ = nullptr;                // position p's cells at cells_ + p * cs_
    int64_t cs_ = 0;                          // the cell stride
    std::vector<SdsaCache> caches_;           // [sparse attention layer]
    SdsaCache mtp_cache_;
    // the DeltaProduct states: kept ([layer][heads][V][K]), a window's after its last row, the convolution histories
    // ([layer][conv - 1][conv_cols]); a window's rows' inputs, convolutions and decays ([layer][kRows][...])
    float *gs_ = nullptr, *gs_win_ = nullptr, *gconv_ = nullptr;
    float *rec_in_ = nullptr, *rec_conv_ = nullptr, *rec_ab_ = nullptr;
    size_t gs_floats_ = 0, gconv_floats_ = 0;
    Graphs windows_, settles_, drafts_;
    float* logits_ = nullptr;                // [kRows][V]
    float* h_last_ = nullptr;                // [E] the state of the row before mtp_next_; tap_ follows it
    float* tap_ = nullptr;                   // [kRows][E] the last window's rows' final normed states
    int64_t win_pos_ = 0;                    // the last window's first position and rows (0 rows: settled)
    int win_rows_ = 0;
    std::vector<int32_t> win_tok_;
    int64_t mtp_next_ = 0;                   // the MTP's caches hold the positions before it
    bool stale_ = false;                     // a failed call left the state unknown
    int32_t *pick_ = nullptr, *pick_h_ = nullptr, *io_h_ = nullptr;
    cudaEvent_t stage_ev_[kStage] = {};
    uint64_t stage_n_ = 0;
    float *bias_ = nullptr, *bias_row_ = nullptr;   // [V] a request's bias and one redraw's
    bool bias_on_ = false;
    int32_t* hist_ = nullptr;                // the penalties' tokens, device
    int hist_len_ = 0, hist_cap_ = 0;
    kernels::SamplerParams sampling_;
    int head_rows_ = 0;
    int64_t lookups_ = 0;
    // the drafter's positions [kMaxDrafts], anchor and picks [1 + kMaxDrafts], probabilities [kMaxDrafts]; pinned copies
    int32_t *dio_ = nullptr, *dio_h_ = nullptr;
    float *dprob_ = nullptr, *dprob_h_ = nullptr;
    int pending_ = 0;
};

}  // namespace qwada::models::mistral5
