#pragma once

#include "qwada/core/conversation_cache.hpp"
#include "qwada/models/qwen4exp/decode/layer.hpp"
#include "qwada/models/qwen4exp/decode/session.hpp"

#include <array>
#include <atomic>
#include <string>
#include <thread>
#include <vector>

namespace qwada::core {

// Caller synchronizes the device before saving, and after restoring all layers.
// include_index is false for the draft layer (its attention has no indexer).
size_t conversation_kv_bytes(const QsaState& state, const ModelGeometry& g, int64_t upto, bool include_index);
/// Bytes of a session's K/V on their way to an image; `cell` is the lowest cell they belong to.
struct ConversationKvPiece {
    int64_t cell = 0;
    uint8_t* dst = nullptr;
    const uint8_t* src = nullptr;
    size_t bytes = 0;
    bool in_ram = false;   ///< `src` is host memory (a streamed layer's own copy)
    bool in_slots = false; ///< `src` is a K/V slot, which other cells take once the session outgrows its pool
};
// With `pieces`, the image's buffers are sized and the copies into them listed instead of made.
// A nonzero unchanged_tokens is valid only for storage retained from an image
// actually restored into this session, bounded by every subsequent rewrite.
// Equal token IDs alone do not establish that its K/V bytes are unchanged.
bool conversation_kv_save(ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                          int64_t upto, bool include_index, std::string& error,
                          int64_t unchanged_tokens = 0, size_t* reused_bytes = nullptr,
                          ConversationKvStream::Layer* ranges = nullptr,
                          std::vector<ConversationKvPiece>* pieces = nullptr);
bool conversation_kv_capture_bytes(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                                   int64_t upto, bool include_index, size_t& bytes, std::string& error);
// No CUDA calls or destination writes. Used for whole-session prevalidation.
bool conversation_kv_validate(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                              int64_t upto, bool include_index, std::string& error,
                              const ConversationKvStream::Layer* ranges = nullptr);
bool conversation_kv_restore(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                             int64_t upto, bool include_index, std::string& error,
                              const ConversationKvStream::Layer* ranges = nullptr);
// The K/V up to `upto` of `from` into `to` (the same layout) without a host copy: what a save of `from` and a
// restore of it into `to` leave there.
bool conversation_kv_copy(const QsaState& from, const QsaState& to, const ModelGeometry& g, int64_t upto,
                          bool include_index, std::string& error);
// Diagnostic read-back after a synchronized restore. Uses 64 KiB of stack
// workspace, compares authoritative bytes and resident draft-ring pages, and
// fingerprints the authoritative payload only. Never changes model state.
bool conversation_kv_verify(const ConversationKv& image, const QsaState& state, const ModelGeometry& g,
                            int64_t upto, bool include_index, uint64_t& fingerprint, std::string& error);

struct ConversationStateSizes {
    size_t gdn = 0, ple = 0, tail = 0, dead = 0, block_pos = 0;
};
/// Whole-model sizes: `gdn` covers every GDN layer, the indexer sizes are per QSA layer.
bool conversation_state_sizes(const ModelGeometry& g, ConversationStateSizes& sizes, std::string& error);
/// The same for one session's layer carve: `gdn` covers its `gdn_alloc` rows; the per-QSA-layer sizes
/// apply to each owned state [qsa_ord0, qsa_ord0 + qsa_alloc).  Rejects an inconsistent carve.  Checkpoints,
/// snapshots and their validation all use this: a session saves and restores only the state it owns.
bool conversation_session_sizes(const ModelGeometry& g, const SessionState& session, ConversationStateSizes& sizes,
                                std::string& error);
bool conversation_checkpoint_validate(const ConversationCheckpoint& checkpoint, const SessionState& session,
                                      const ModelGeometry& g, std::string& error);
bool conversation_checkpoint_save(ConversationCheckpoint& checkpoint, const SessionState& session,
                                  const ModelGeometry& g, std::string& error);
/// Overwrites the running state of layers [layer_lo, layer_hi) in a whole-model checkpoint with `part`'s, a session
/// that holds those layers (another card's share of a prompt read).  The caller has synchronized `part`'s device.
bool conversation_checkpoint_save_layers(ConversationCheckpoint& checkpoint, const SessionState& part,
                                         const ModelGeometry& g, int64_t layer_lo, int64_t layer_hi, std::string& error);
/// Saves a checkpoint's GDN recurrences off the caller's critical path: the device state is copied into a spare
/// device buffer at device bandwidth, and a helper thread moves it through a page-locked buffer to the checkpoint's
/// host bytes while the caller carries on.  The checkpoint's `gdn` bytes are valid only once finish() has returned
/// true; nothing may read or write them before then.  Copies of the checkpoint share them, and the deferral holds
/// them until then.  The caller synchronizes the device before save(), as
/// for a plain save.
class ConversationCheckpointDeferral {
public:
    ConversationCheckpointDeferral() = default;
    ~ConversationCheckpointDeferral();
    ConversationCheckpointDeferral(const ConversationCheckpointDeferral&) = delete;
    ConversationCheckpointDeferral& operator=(const ConversationCheckpointDeferral&) = delete;
    /// Allocates the spare buffer on the current device and the page-locked one (host_alloc: a host_plan hold of
    /// `bytes` made earlier gives its RAM); save() falls back to a plain save without the spare, to a copy straight
    /// into the checkpoint's bytes without the page-locked one.
    bool reserve(size_t bytes, std::string& error);
    bool save(ConversationCheckpoint& checkpoint, const SessionState& session, const ModelGeometry& g,
              std::string& error);
    /// A view of `session` whose running state is the spare buffer and a small one beside it, for what is taken while the
    /// session moves on; save() from it copies no recurrence on the device. Null without the spare. The buffers are free once
    /// finish() has returned, until the next save() or until something is written to the view.
    const SessionState* apart(const SessionState& session, const ModelGeometry& g, std::string& error);
    /// The host bytes still being written (null: none in flight).
    const void* pending() const { return dst_; }
    /// Waits for the host copy; false if it failed (the checkpoint's gdn bytes are then unusable).
    bool finish(std::string& error);

private:
    void* spare_ = nullptr;
    void* pinned_ = nullptr;
    void* stream_ = nullptr;
    size_t cap_ = 0;
    void* beside_ = nullptr;         // the n-gram history and the indexer's tails of apart()
    SessionState apart_;
    std::vector<QsaState> apart_qsa_;
    std::thread worker_;
    const void* dst_ = nullptr;
    CheckpointBytes held_;
    int status_ = 0;
};
/// Copies a parked conversation's K/V to its image beside the request that takes over its session. The cells the request
/// writes first go first: before it writes any it calls wait() with their range, and before the cells are unmapped or
/// anything reads, moves out or frees the image, finish().
class ConversationKvDeferral {
public:
    static constexpr int64_t kBlockCells = 1024;                  ///< cells a piece spans at most
    static constexpr size_t kHalfBytes = size_t(4) << 20;         ///< a piece fits one half of the page-locked buffer
    ConversationKvDeferral() = default;
    ~ConversationKvDeferral();
    ConversationKvDeferral(const ConversationKvDeferral&) = delete;
    ConversationKvDeferral& operator=(const ConversationKvDeferral&) = delete;
    bool reserve(std::string& error);
    bool ready() const { return ready_; }
    /// `image` names the image the pieces belong to until finish(). The cells from `first` on go before those below it.
    void start(std::vector<ConversationKvPiece> pieces, const SessionState& session, const void* image,
               int64_t first = 0);
    const void* pending() const { return image_; }
    /// A copy out of this session's cells is under way.
    bool holds(const SessionState& session) const { return image_ != nullptr && owner_ == session.qsa_states; }
    /// Until the cells [from, to) have left, and with `slots` every one that is in a slot.
    void wait(int64_t from, int64_t to, bool slots = false);
    /// Every cell has left the session.
    bool copied() const;
    /// False if the copy failed (the image is then unusable).
    bool finish(std::string& error);

private:
    void copy(int dev);
    std::vector<ConversationKvPiece> pieces_;
    std::atomic<size_t> left_{0};   // the pieces before it have left the session
    std::thread worker_;
    const void* owner_ = nullptr;
    const void* image_ = nullptr;
    void* stream_ = nullptr;
    void* pinned_ = nullptr;
    std::array<void*, 2> events_{};
    bool ready_ = false;
    int status_ = 0;
};
/// What a capture leaves to finish later: the running state's copy, and the session's own K/V as pieces to start.
struct ConversationDeferredCapture {
    ConversationCheckpointDeferral* state = nullptr;
    std::vector<ConversationKvPiece>* kv = nullptr;
};
bool conversation_checkpoint_restore(const ConversationCheckpoint& checkpoint, SessionState& session,
                                     const ModelGeometry& g, std::string& error);
// The running state after `ids` of `from` into `to` (the same carve) without a host copy: what a checkpoint of `from`
// and its restore into `to` leave there. The caller has synchronized the device.
bool conversation_state_copy(const SessionState& from, SessionState& to, const std::vector<int32_t>& ids,
                             const ModelGeometry& g, std::string& error);

class DFlash2;
struct ConversationView {
    const std::vector<int32_t>& ids;
    const std::vector<ConversationImageKey>& images;
    const std::vector<ConversationCheckpoint>& checkpoints;
    bool cvec;
    const DFlash2* drafter = nullptr;
    int draft_slot = -1;   ///< the slot whose draft context goes along, -1: the main conversation's
};
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& session,
                                 const ModelGeometry& g, const QsaState& draft, size_t& bytes, std::string& error);
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& session, const ModelGeometry& g,
                                         const QsaState& draft, size_t& bytes, std::string& error);
// The capture estimate includes retained capacity and transient segment directories;
// only estimate - reuse.bytes() requires additional physical RAM. Capture consumes
// the uniquely owned reusable buffers, including on failure.
// Caller admits the estimate before invoking capture. Allocation failures propagate
// to the RAM policy; the active session is never modified by capture.
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view,
                                const SessionState& session, const ModelGeometry& g,
                                const QsaState& draft, std::string& error,
                                ConversationKvReuse reuse = {}, size_t* reused_bytes = nullptr);
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& session,
                                    const ModelGeometry& g, const QsaState& draft, std::string& error);
enum class ConversationRestore { restored, invalid, transfer_failed };
// Invalid images are rejected before any CUDA call/write. Transfer failure may
// leave partial state: caller MUST NOT continue inference from that session.
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& session,
                                                   const ModelGeometry& g, const QsaState& draft,
                                                   std::string& error);

// The same with `draft == nullptr`: an image WITHOUT the draft layer's K/V (kv holds the session's own QSA layers
// only).  A layer split's later stages park this way; the draft ring is saved once, with the first stage's image.
// An image is validated and restored with the same kind of call it was saved with (a K/V layer count mismatch is
// rejected as invalid).
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& session, const ModelGeometry& g,
                                 const QsaState* draft, size_t& bytes, std::string& error,
                                 bool metadata_only = false);
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& session, const ModelGeometry& g, const QsaState* draft,
                                         size_t& bytes, std::string& error);
// Bind a checked, backed prefix for the store's direct restore, after parking the outgoing session.
bool conversation_stream_target(ConversationKvStream& stream, const SessionState& ss, const ModelGeometry& g,
                                const QsaState* draft, int64_t upto, std::string& error);
// With `defer`, the image is complete only once what it leaves has finished.
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view, const SessionState& session,
                                const ModelGeometry& g, const QsaState* draft, std::string& error,
                                ConversationKvReuse reuse = {}, size_t* reused_bytes = nullptr,
                                ConversationKvStream* stream = nullptr, const std::function<bool()>& yield = {},
                                const ConversationDeferredCapture& defer = {});
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& session,
                                    const ModelGeometry& g, const QsaState* draft, std::string& error,
                                    const ConversationKvStream* stream = nullptr);
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& session,
                                                   const ModelGeometry& g, const QsaState* draft, std::string& error,
                                                   const ConversationKvStream* stream = nullptr);

} // namespace qwada::core
