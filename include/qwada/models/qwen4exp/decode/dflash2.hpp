#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace qwada::core {

class NativeHead;
struct ConversationCheckpoint;

class DFlash2 {
public:
    static constexpr int hidden = 2048;
    static constexpr int block = 8;
    static constexpr int window = 2048;
    // Each checkpoint tap reads the following layer's attention mix.
    static constexpr std::array<int, 5> capture_layers = {20, 24, 28, 32, 36};

    DFlash2();
    ~DFlash2();
    DFlash2(const DFlash2&) = delete;
    DFlash2& operator=(const DFlash2&) = delete;

    static bool uses_mtp(const std::string& directory);
    /// `draft_vocab`: the pack's draft vocabulary (base ids ascending, then the added ids), or empty for every head row.
    /// `slots`: the conversations kept beside the main one, which every call without a slot works on.
    bool load(const std::string& directory, const NativeHead& head, int64_t vocab, int context_cap,
              const std::vector<int32_t>& draft_vocab, std::string& err, bool flash_next = false, int slots = 0);
    bool uses_mtp() const;
    /// Backing held now plus the extra needed through cells. Only DMTP has a growing prefix.
    uint64_t prefix_bytes(int64_t cells) const;
    void limit_prefix(uint64_t bytes);
    void prepare_request(int64_t n, bool reset, bool images);
    /// A request's prompt: its tokens the draft vocabulary lacks get head rows of their own.
    void begin_request(const int64_t* prompt, int64_t n, int64_t resume);
    bool active() const;
    bool ready(int64_t next, int slot = -1) const;
    // Additional bytes to capture, counting pages already held by this snapshot only once.
    size_t context_bytes(int64_t pos, const std::vector<ConversationCheckpoint>* held = nullptr, int slot = -1) const;
    void save_context(ConversationCheckpoint& checkpoint, int slot = -1) const;
    bool restore_context(const ConversationCheckpoint& checkpoint);
    bool wait(std::string& err);

    bool tap_prefill(uint16_t* features, int64_t layer, const uint16_t* rows, int count, void* stream, std::string& err,
                     const float* residual = nullptr);
    void tap_verify(int64_t layer, const float* rows, int count, void* stream, const float* residual = nullptr);
    bool commit_prefill(const uint16_t* features, int64_t pos, int rows, void* stream, std::string& err);
    bool commit_verify(int64_t pos, int rows, std::string& err);
    /// `conf` (or null): each draft's softmax share among its selector candidates; with DMTP, conf[0] is the caller's
    /// (the MTP draft's) and is kept.
    bool propose(int32_t anchor, int64_t pos, int count, int32_t* drafts, std::string& err,
                 const float* mtp_hidden = nullptr, float* conf = nullptr);
    // ---- batch windows: the slots' conversations
    int main_store() const;
    /// Conversation `from`'s first `cells` tokens into `to` (slots, main_store()).
    bool copy_store(int from, int to, int64_t cells, std::string& err);
    /// Context from window rows [row, row + rows), which slot `slot` holds from `pos` on.
    bool commit_slot(int slot, int row, int64_t pos, int rows, std::string& err);
    struct SlotDraft {
        int slot;
        int32_t anchor;
        int64_t pos;
        int count;
        int32_t* drafts;
        float* conf;
    };
    /// Every slot's block at once; returns when all are drafted.
    bool propose_slots(const SlotDraft* drafts, int n, std::string& err);

    /// Runs once, right after propose launches the draft, while it runs.
    void set_launch_hook(std::function<void()> fn) { launch_hook_ = std::move(fn); }

private:
    struct State;
    std::unique_ptr<State> state_;
    std::function<void()> launch_hook_;
};

}  // namespace qwada::core
