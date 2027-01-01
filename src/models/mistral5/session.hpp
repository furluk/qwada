// src/models/mistral5/session.hpp - one conversation of Mistral 5: a slot of the decode windows' memory, its sampling, and the
// calls a server makes on it, alone or together with other conversations. Adapted from Basalt.
#pragma once

#include "models/mistral5/window.hpp"
#include "qwada/kernels/sampler.hpp"

#include <string>
#include <vector>

namespace qwada::models::mistral5 {

class Session final : public model::ModelSession {
public:
    explicit Session(const Mistral5Model& m) : m_(m), g_(m.geo()), win_(m.windows()) {}
    ~Session() override;
    bool init(std::string& err);

    model::Result prepare() override;
    int max_window() const override { return m_.window(); }
    std::string info_words() const override;
    ExpertCounts expert_counts() const override;
    int64_t expert_slots() const override;
    model::Result probe_env(program::ProbeEnv& env) override;

    // session_decode.cpp
    model::Result decode_window(const model::DecodeRequest& r) override;
    /// One window over the requests of several sessions, at most kRows rows in all, every row drawn.
    static model::Result decode_joint(Session* const* s, const model::DecodeRequest* r, int n);
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const float* bias, int32_t& token) override;
    model::Result copy_logits(int row, float* out) override;
    int scored_window() const override { return kRows; }
    model::Result draft_begin(int32_t anchor, int64_t pos) override;
    static model::Result draft_joint(Session* const* s, const int32_t* anchors, const int64_t* pos, int n);
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n) override;

    // session_prompt.cpp
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    /// The prompts of several sessions in one chunk (LoadedModel::prefill_joint).
    static model::Result read_joint(Session* const* s, const model::PrefillRequest* r, int n);
    void end_prompt() override;
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               const std::function<model::Beside(double, bool)>& between) override;
    model::Result prefill_embeddings(const model::PrefillRequest& r, const float* rows) override;

    // session_state.cpp
    model::Result reserve(int64_t positions) override;
    model::Result release() override;
    model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    size_t running_bytes() const override;
    model::Result save_running(uint8_t* host, int64_t pos) override;
    model::Result restore_running(const uint8_t* host, int64_t pos) override;
    size_t cells_bytes(int64_t positions) const override { return (size_t) (positions * (win_.value_bytes() + win_.key_bytes())); }
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    bool copies_conversations() const override { return true; }
    model::Result copy_conversation(model::ModelSession& from, int64_t positions, const uint8_t* running) override;
    /// Even a short read costs more than the file: it runs as decode windows, or copies in the experts off the card.
    int64_t disk_min_tokens() const override { return 512; }

private:
    /// A session's rows of a window whose picks are drawn: its request's from t0 on, their logits from `row` on.
    struct Head {
        Session* s = nullptr;
        const model::DecodeRequest* r = nullptr;
        int t0 = 0, rows = 0, row = 0;
    };

    static model::Result fail(const std::string& why) { return {model::Status::Error, "mistral5: " + why}; }
    std::string refused(const model::DecodeRequest& r) const;
    bool settle(int64_t pos, std::string& err);
    void take_state(int64_t pos);
    /// The slot's rows and its indexer keys: where they lie, and a position's bytes.
    std::vector<std::pair<uint8_t*, int64_t>> cell_ranges() const {
        return {{win_.values(st_.id), win_.value_bytes()}, {win_.keys(st_.id), win_.key_bytes()}};
    }
    static bool draw(Windows& win, const Head* heads, int n, std::string& err);
    bool set_draw(const Head& h, std::string& err);

    // session_prompt.cpp
    /// The slot's memory as a pass reads into it.
    struct Reading {
        std::vector<SdsaCache> caches;
        PromptState st;
    };
    Reading reading() const;
    /// The rows before `pos` are in.
    void read_up_to(int64_t pos);
    model::Result read(const model::PrefillRequest& r, const float* embeddings);
    /// The request's rows, `share` of them done: other sessions' windows may run now.
    model::Beside between(const std::function<model::Beside(double, bool)>& windows, int reader, double share, bool waiting, std::string& err) const;
    /// `plan` makes room and opens the prompt path's buffers for the rows from one of the request's on.
    bool read_passes(const model::PrefillRequest& r, const float* embeddings, const std::function<bool(int)>& plan, bool& stopped, std::string& err);
    /// The slots that write a reply now.
    static std::vector<int> busy(const model::PrefillRequest& r);
    bool read_windows(const model::PrefillRequest& r, const float* embeddings, bool& stopped, std::string& err);

    const Mistral5Model& m_;
    const Geometry& g_;
    Windows& win_;
    SlotState st_{-1};
    float* bias_ = nullptr;                  // [V] the request's bias
    bool bias_on_ = false;
    int32_t* hist_ = nullptr;                // the penalties' tokens, device
    int hist_len_ = 0, hist_cap_ = 0;
    kernels::SamplerParams sampling_;
    int head_rows_ = 0, head_row_ = 0;       // the last window's rows with logits, the first one's place among them
    uint64_t head_serial_ = 0;               // that window's number
    int draft_lane_ = 0, pending_ = 0;
};

}  // namespace qwada::models::mistral5
