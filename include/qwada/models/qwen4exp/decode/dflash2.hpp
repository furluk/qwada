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
    /// Backing a conversation holds now plus the extra needed through cells. Only DMTP has a growing prefix.
    uint64_t prefix_bytes(int64_t cells, int slot = -1) const;
    /// What a conversation's prefix may back in all, and the sum over all conversations.
    void limit_prefix(uint64_t bytes, int slot = -1);
    uint64_t prefix_grant(int slot = -1) const;
    uint64_t prefix_grants() const;
    /// True when `cells` need a larger grant; says so once per stretch of cells, whatever the answer was.
    bool wants_grant(int64_t cells, int slot = -1);
    void prepare_request(int64_t n, bool reset, bool images);
    /// A request's prompt: its tokens the draft vocabulary lacks get head rows of their own.
    void begin_request(const int64_t* prompt, int64_t n, int64_t resume);
    bool active(int slot = -1) const;
    bool ready(int64_t next, int slot = -1) const;
    // Additional bytes to capture, counting pages already held by this snapshot only once.
    size_t context_bytes(int64_t pos, const std::vector<ConversationCheckpoint>* held = nullptr, int slot = -1) const;
    void save_context(ConversationCheckpoint& checkpoint, int slot = -1) const;
    bool restore_context(const ConversationCheckpoint& checkpoint);
    bool wait(std::string& err);

    bool tap_prefill(uint16_t* features, int64_t layer, const uint16_t* rows, int count, void* stream, std::string& err,
                     const float* residual = nullptr);
    void tap_verify(int64_t layer, const float* rows, int count, void* stream, const float* residual = nullptr);
    /// `slot`: the store the context goes to (-1: the main one); `first`: its first row among the tapped features.
    bool commit_prefill(const uint16_t* features, int64_t pos, int rows, void* stream, std::string& err, int slot = -1,
                        int64_t first = 0);
    bool commit_verify(int64_t pos, int rows, std::string& err);
    /// `conf` (or null): each draft's softmax share among its selector candidates; with DMTP, conf[0] is the caller's
    /// (the MTP draft's) and is kept.
    bool propose(int32_t anchor, int64_t pos, int count, int32_t* drafts, std::string& err,
                 const float* mtp_hidden = nullptr, float* conf = nullptr);
    // ---- batch windows: the slots' conversations
    int main_store() const;
    /// Conversation `from` becomes `to`'s (slots, main_store()); `from` holds nothing after.
    void move_store(int from, int to);
    /// Its first `cells` tokens into `to`, where both go on.
    bool copy_store(int from, int to, int64_t cells, std::string& err);
    /// Gives back what the slot backs past `cells`.
    void trim_store(int slot, int64_t cells);
    struct SlotRows {
        int slot;
        int row, rows;   ///< the window rows it keeps, [row, row + rows)
        int64_t pos;     ///< of the first
    };
    /// Context from the kept rows of a window of `window_rows`.
    bool commit_slots(const SlotRows* kept, int n, int window_rows, std::string& err);
    struct SlotDraft {
        int slot;
        int32_t anchor;
        int64_t pos;
        int count;
        int32_t* drafts;   ///< with DMTP, drafts[0] and conf[0] are the native MTP's
        float* conf;
        const float* mtp_head = nullptr;   ///< DMTP: the head input the native draft came from
    };
    /// Starts the slots' blocks in one graph, with DMTP after the event `heads_ready`, and waits for them.
    bool launch_slots(const SlotDraft* drafts, int n, std::string& err, void* heads_ready = nullptr);
    bool collect_slots(const SlotDraft* drafts, int n, std::string& err);

    /// Runs once, right after propose launches the draft, while it runs.
    void set_launch_hook(std::function<void()> fn) { launch_hook_ = std::move(fn); }

private:
    struct State;
    std::unique_ptr<State> state_;
    std::function<void()> launch_hook_;
};

}  // namespace qwada::core
