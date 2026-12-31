// CPU-only ownership and matching policy for --serve's parked conversations.
// Token equality, image identity, and steering mode are all required for reuse.
#pragma once

#include "qwada/core/conversation_buffer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace qwada::core {

/// Byte storage for a checkpoint's running state.  Large blocks go back to a small shared pool instead of the OS and
/// are handed out again without being zeroed: a fresh block of this size costs more in page faults and zero-fill
/// than the device copy into it, and a checkpoint is saved on the request path.  A server reserves the blocks its
/// checkpoints take at their most before its RAM tier is sized, and the pool keeps that many through a RAM shed.
template <class T>
struct PooledAlloc {
    using value_type = T;
    static constexpr size_t kMinBytes = size_t(1) << 20;   // smaller blocks are not worth pooling
    static constexpr size_t kMaxBlocks = 4;                // blocks kept beyond the reserved ones; the rest are freed
    PooledAlloc() = default;
    template <class U>
    PooledAlloc(const PooledAlloc<U>&) noexcept {}
    T* allocate(size_t n) {
        const size_t bytes = n * sizeof(T);
        if (bytes >= kMinBytes) {
            Pool& p = pool();
            std::lock_guard<std::mutex> lk(p.mu);
            for (size_t i = 0; i < p.blocks.size(); ++i)
                if (p.blocks[i].second == bytes) {
                    T* r = static_cast<T*>(p.blocks[i].first);
                    p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) i);
                    return r;
                }
        }
        return static_cast<T*>(::operator new(bytes));
    }
    void deallocate(T* ptr, size_t n) noexcept {
        const size_t bytes = n * sizeof(T);
        if (bytes >= kMinBytes) {
            Pool& p = pool();
            std::lock_guard<std::mutex> lk(p.mu);
            if (p.blocks.size() < kMaxBlocks + p.reserved) {
                p.blocks.emplace_back(ptr, bytes);
                return;
            }
        }
        ::operator delete(ptr);
    }
    template <class U>
    void construct(U* p) noexcept { ::new (static_cast<void*>(p)) U; }   // resize leaves new bytes as they are
    template <class U, class... A>
    void construct(U* p, A&&... a) { ::new (static_cast<void*>(p)) U(std::forward<A>(a)...); }
    /// Allocates `count` blocks of `bytes` now, their pages written, for checkpoints to take.  False when they cannot
    /// be allocated (none is kept then).
    static bool reserve(size_t bytes, size_t count) {
        if (bytes < kMinBytes || count == 0) return true;
        std::vector<void*> got;
        for (size_t i = 0; i < count; ++i) {
            void* b = ::operator new(bytes, std::nothrow);
            if (b == nullptr) {
                for (void* x : got) ::operator delete(x);
                return false;
            }
            std::memset(b, 0, bytes);
            got.push_back(b);
        }
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        for (void* b : got) p.blocks.emplace_back(b, bytes);
        p.reserved += count;
        return true;
    }
    /// Frees the blocks the pool keeps beyond the reserved ones; returns their bytes.
    static size_t release_pooled() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        size_t n = 0;
        while (p.blocks.size() > p.reserved) {
            n += p.blocks.back().second;
            ::operator delete(p.blocks.back().first);
            p.blocks.pop_back();
        }
        return n;
    }
    template <class U>
    bool operator==(const PooledAlloc<U>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const PooledAlloc<U>&) const noexcept { return false; }

private:
    struct Pool {
        std::mutex mu;
        std::vector<std::pair<void*, size_t>> blocks;
        size_t reserved = 0;
    };
    static Pool& pool() {
        static Pool* p = new Pool;   // never destroyed: checkpoints may outlive static destruction
        return *p;
    }
};

/// One part of a checkpoint's running state.  Copies share the bytes: a slot, a parked conversation and the session
/// hold the same checkpoint.  Reading never copies; edit() and the size changes give the holder bytes of its own first.
class CheckpointBytes {
    using Block = std::vector<uint8_t, PooledAlloc<uint8_t>>;

public:
    using allocator_type = Block::allocator_type;

    size_t size() const { return b_ ? b_->size() : 0; }
    size_t capacity() const { return b_ ? b_->capacity() : 0; }
    bool empty() const { return size() == 0; }
    const uint8_t* data() const { return b_ ? b_->data() : nullptr; }
    const uint8_t* begin() const { return data(); }
    const uint8_t* end() const { return data() + size(); }
    bool operator==(const CheckpointBytes& o) const {
        return b_ == o.b_ || (size() == o.size() && std::equal(begin(), end(), o.begin()));
    }

    uint8_t* edit() { return own().data(); }
    void resize(size_t n) { if (n != size()) own().resize(n); }   // new bytes are not written
    void assign(size_t n, uint8_t v) {
        b_ = std::make_shared<Block>();
        b_->assign(n, v);
    }

private:
    Block& own() {
        if (!b_) b_ = std::make_shared<Block>();
        else if (b_.use_count() != 1) b_ = std::make_shared<Block>(*b_);
        else std::atomic_thread_fence(std::memory_order_acquire);   // the last other holder may be another thread's
        return *b_;
    }
    std::shared_ptr<Block> b_;
};

struct ConversationImageKey {
    int64_t start = 0;
    uint64_t hash = 0;
    bool operator==(const ConversationImageKey&) const = default;
};

// Full-attention draft K/V. Completed pages are immutable across turns.
struct ConversationDraftPage {
    static constexpr int64_t cells = 4096;
    std::array<uint8_t, 8 * 1024 * 1024> data;
};
using DraftPagePtr = std::shared_ptr<const ConversationDraftPage>;

struct ConversationCheckpoint {
    /// What took the checkpoint: the end of a prompt, a fixed stride inside a long one, or the end of the system prompt.
    enum Source : uint8_t { kTurnEnd = 0, kPeriodic = 1, kRoot = 2 };
    Source source = kTurnEnd;
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    /// The model's running state, its parts as the model names them.
    CheckpointBytes state_a, state_b, state_c, state_d, state_e;
    CheckpointBytes draft;   // optional model-specific speculative state at this exact position
    std::vector<DraftPagePtr> draft_pages;
    uint64_t used = 0; // upstream root-pinned/LRU checkpoint retention
    // Ordinary layer-split checkpoints retain each device's running state.
    // Whole-session parking is currently single-GPU and rejects these parts.
    std::vector<ConversationCheckpoint> stage_parts;

    size_t bytes() const {
        size_t n = ids.capacity() * sizeof(int32_t) + imgs.capacity() * sizeof(ConversationImageKey) +
               state_a.capacity() + state_b.capacity() + state_c.capacity() + state_d.capacity() + state_e.capacity() + draft.capacity() +
               draft_pages.capacity() * sizeof(DraftPagePtr) + draft_pages.size() * sizeof(ConversationDraftPage) +
               stage_parts.capacity() * sizeof(ConversationCheckpoint);
        for (const auto& part : stage_parts) n += part.bytes();
        return n;
    }
};

// Identity-layout K/V pages and completed indexer rows. For streamed layers the
// source is the authoritative host pool, NOT the replaceable VRAM slots.
struct ConversationKv {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    ConversationBuffer k, v, k_scale, v_scale, pooled;
    size_t bytes() const {
        return k.bytes() + v.bytes() + k_scale.bytes() + v_scale.bytes() + pooled.bytes();
    }
};

// Non-owning ranges in the authoritative session pools. The caller keeps the
// session idle until the store finishes transferring the last piece.
struct ConversationKvStream {
    struct Region { uint8_t* data = nullptr; size_t bytes = 0; };
    using Layer = std::array<Region, 5>;
    std::vector<Layer> layers;
    bool (*copy)(void*, const void*, size_t) = nullptr;
};

/// Layer-split parking: each running checkpoint holds the first stage's state and, in `stage_parts`, one part per
/// later stage; a parked conversation keeps them in one image per stage.  `split` MOVES the checkpoints apart (no
/// running state is copied): the complete ones (a part for each of `stages` stages) into `stage0` and `parts[k]`,
/// every part carrying the checkpoint's ids / images / LRU stamp, the others aside; `merge` puts them back in their
/// original order.  merge(split(x)) == x.
struct ConversationCheckpointSplit {
    std::vector<ConversationCheckpoint> stage0;
    std::vector<std::vector<ConversationCheckpoint>> parts;   ///< [stage][checkpoint]
    std::vector<ConversationCheckpoint> rest;                 ///< not split (no complete set of stage parts)
    std::vector<bool> complete;                               ///< per original position: in stage0/parts or in rest
};

inline ConversationCheckpointSplit conversation_checkpoints_split(std::vector<ConversationCheckpoint>&& checks,
                                                                  size_t stages) {
    ConversationCheckpointSplit out;
    out.parts.resize(stages);
    for (auto& c : checks) {
        const bool whole = c.stage_parts.size() == stages;
        out.complete.push_back(whole);
        if (!whole) { out.rest.push_back(std::move(c)); continue; }
        for (size_t k = 0; k < stages; ++k) {
            ConversationCheckpoint part = std::move(c.stage_parts[k]);
            part.ids = c.ids; part.imgs = c.imgs; part.used = c.used; part.stage_parts.clear();
            out.parts[k].push_back(std::move(part));
        }
        c.stage_parts.clear();
        out.stage0.push_back(std::move(c));
    }
    checks.clear();
    return out;
}

/// false (and `out` empty) when the parts do not line up: a stage with another number of checkpoints, or a part
/// whose ids differ from its checkpoint's.
inline bool conversation_checkpoints_merge(ConversationCheckpointSplit&& split, std::vector<ConversationCheckpoint>& out) {
    out.clear();
    for (const auto& p : split.parts)
        if (p.size() != split.stage0.size()) return false;
    size_t whole = 0, other = 0;
    for (bool c : split.complete) (c ? whole : other) += 1;
    if (!split.complete.empty() && (whole != split.stage0.size() || other != split.rest.size())) return false;
    if (split.complete.empty()) split.complete.assign(split.stage0.size(), true);   // a restored image: all whole
    for (size_t j = 0; j < split.stage0.size(); ++j)
        for (const auto& p : split.parts)
            if (p[j].ids != split.stage0[j].ids) return false;
    size_t w = 0, r = 0;
    for (bool c : split.complete) {
        if (!c) { out.push_back(std::move(split.rest[r++])); continue; }
        ConversationCheckpoint cp = std::move(split.stage0[w]);
        for (auto& p : split.parts) cp.stage_parts.push_back(std::move(p[w]));
        ++w;
        out.push_back(std::move(cp));
    }
    return true;
}

// A session may reference only cells that have not been rewritten since
// this specific store entry was saved or restored. Token equality alone
// does not imply identical K/V bytes.
struct ConversationDiskPrefix {
    uint64_t generation = 0;
    int64_t tokens = 0;
    bool paused = false;

    void limit(int64_t first_dirty) {
        tokens = std::min(tokens, first_dirty);
        if (tokens <= 0) *this = {};
    }
};

struct SavedConversation {
    ConversationDiskPrefix disk_prefix;
    // Runtime compatibility only; NOT a model/weights identity or disk schema.
    std::array<int64_t, 18> geometry{};
    // The session's layer carve the image was captured from ([0, n_layers) on one GPU); restore requires the same.
    int64_t layer_lo = 0, layer_hi = 0;
    ConversationCheckpoint live;
    std::vector<ConversationCheckpoint> checkpoints;
    std::vector<ConversationKv> kv; // main layers followed by the draft layer
    bool cvec = true;
    /// an idle batch slot's conversation moved out of VRAM (ConversationCache::put_slot): outside the byte budget
    bool from_slot = false;
    // with a layer split, the later stages' own images, one per stage, in stage order
    std::vector<SavedConversation> stage_images;

    size_t bytes() const {
        size_t n = live.bytes() + checkpoints.capacity() * sizeof(ConversationCheckpoint) +
                   kv.capacity() * sizeof(ConversationKv);
        for (const auto& s : stage_images) n += s.bytes();
        for (const auto& c : checkpoints) {
            n += c.bytes();
            // A page has a fixed position. Charge it once per image.
            for (size_t i = 0; i < c.draft_pages.size(); ++i) {
                auto shares = [&](const ConversationCheckpoint& p) {
                    return i < p.draft_pages.size() && p.draft_pages[i] == c.draft_pages[i];
                };
                if (shares(live) || std::any_of(checkpoints.data(), &c, shares)) n -= sizeof(ConversationDraftPage);
            }
        }
        for (const auto& k : kv) n += k.bytes();
        return n;
    }
};

struct ConversationKvReuse {
    std::vector<ConversationKv> kv;
    // Original image extent for validation, and the earliest subsequent rewrite.
    int64_t captured_tokens = 0, unchanged_tokens = 0;
    // With a layer split: the later stages' own retained K/V, one per stage, same extents (empty: none)
    std::vector<ConversationKvReuse> stages;
    // Before the session changes, the remaining state can be parked by move.
    SavedConversation ready{};
    size_t bytes() const {
        size_t n = kv.capacity() * sizeof(ConversationKv) + stages.capacity() * sizeof(ConversationKvReuse);
        for (const auto& layer : kv) n += layer.bytes();
        for (const auto& s : stages) n += s.bytes();
        return n + ready.bytes();
    }
};

/// Element-by-element token equality, any token width.  Every caller only asks "equal or not", so this is the shape
/// the bulk path below has to agree with.
template<class Token>
bool conversation_ids_equal_linear(const int32_t* ids, size_t n, const Token* prompt) {
    for (size_t i = 0; i < n; ++i)
        if (!(ids[i] == prompt[i])) return false;
    return true;
}

/// The same answer as `conversation_ids_equal_linear`.  A key is `int32`, and a prompt is `int32` in the serving path,
/// so that case compares in bulk (`memcmp` over the slice); any other token width falls back to the element-wise loop.
template<class Token>
bool conversation_ids_equal(const int32_t* ids, size_t n, const Token* prompt) {
    if constexpr (std::is_same_v<Token, int32_t>) return std::memcmp(ids, prompt, n * sizeof(int32_t)) == 0;
    else return conversation_ids_equal_linear(ids, n, prompt);
}

template<class Token>
int64_t conversation_prefix(const ConversationCheckpoint& c, const std::vector<Token>& prompt,
                            const std::vector<ConversationImageKey>& images) {
    const size_t n = c.ids.size();
    // The last prompt token always starts the next verify window.
    if (n == 0 || n >= prompt.size() || !conversation_ids_equal(c.ids.data(), n, prompt.data())) return 0;
    size_t j = 0;
    for (const auto& image : images) {
        if (image.start >= (int64_t) n) continue;
        if (j == c.imgs.size() || !(c.imgs[j++] == image)) return 0;
    }
    if (j != c.imgs.size()) return 0;
    return (int64_t) n;
}

class ConversationCache {
public:
    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
        bool live = false;
    };

    ConversationCache(size_t budget, size_t slots) : budget_(budget), slots_(slots) {}
    bool enabled() const { return budget_ != 0 && slots_ != 0; }
    size_t bytes() const { return bytes_ + reuse_.bytes(); }
    size_t size() const { return entries_.size(); }
    size_t parked_tokens() const {
        size_t total = 0;
        for (const auto& e : entries_) total += e.live.ids.size();
        return total;
    }
    /// the idle slots' conversations among them (put_slot) and their bytes
    size_t slot_size() const { return slot_count_; }
    size_t slot_bytes() const { return slot_bytes_; }
    size_t evictions() const { return evictions_; }

    // Retain only the restored K/V buffers, not duplicate running checkpoints.
    // This optimization never evicts a parked conversation to make itself fit.
    // `stage_kv`: with a layer split, the later stages' restored K/V (one per stage), retained with the first's.
    // `owner`: the session the buffers were restored into; only that session's own state may be captured with them.
    void retain(std::vector<ConversationKv>&& kv, int64_t tokens,
                std::vector<std::vector<ConversationKv>>&& stage_kv = {}, const void* owner = nullptr) {
        reuse_ = {};
        reuse_owner_ = owner;
        ConversationKvReuse candidate{std::move(kv), tokens, tokens, {}};
        for (auto& k : stage_kv) candidate.stages.push_back(ConversationKvReuse{std::move(k), tokens, tokens, {}});
        if (enabled() && candidate.bytes() <= budget_ - (bytes_ - slot_bytes_)) reuse_ = std::move(candidate);
    }
    bool retain_ready(SavedConversation&& image, const void* owner) {
        if (!image.stage_images.empty() || image.live.ids.empty() || !can_fit(image.bytes(), slot_bytes_)) return false;
        const auto n = (int64_t) image.live.ids.size();
        reuse_ = {std::move(image.kv), n, n, {}, std::move(image)};
        reuse_owner_ = owner;
        return true;
    }
    void limit_reuse(int64_t first_dirty) {
        reuse_.ready = {};
        reuse_.unchanged_tokens = std::min(reuse_.unchanged_tokens, first_dirty);
        for (auto& s : reuse_.stages) s.unchanged_tokens = std::min(s.unchanged_tokens, first_dirty);
        if (reuse_.unchanged_tokens <= 0) reuse_ = {};
    }
    // Buffers retained for another session (a batch slot's, or the one a slot's copy has since overwritten) hold
    // another conversation's K/V: they are dropped, never handed to this session's capture.
    void drop_reuse_unless(const void* owner) {
        if (owner != reuse_owner_) reuse_ = {};
    }
    ConversationKvReuse take_reuse(const void* owner = nullptr) {
        drop_reuse_unless(owner);
        return std::exchange(reuse_, {});
    }
    size_t retained_bytes() const { return reuse_.bytes(); }
    bool can_fit(size_t incoming, size_t held = 0) const {
        return enabled() && held <= budget_ && incoming <= budget_ - held &&
               entries_.size() - slot_count_ < slots_ && budgeted_bytes() <= budget_ - held - incoming;
    }

    template<class Token>
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) const {
        Match best;
        // Ties prefer the most recently parked branch. The caller prefers its
        // already-active state when that offers the same prefix length.
        for (size_t i = entries_.size(); i-- > 0;) {
            const auto& e = entries_[i];
            if (e.cvec != cvec) continue;
            auto consider = [&](const ConversationCheckpoint& c, bool live) {
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > best.tokens) best = {i, n, live};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        return best;
    }

    SavedConversation take(size_t index) {
        SavedConversation out = std::move(entries_.at(index));
        entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
        forget(out);
        return out;
    }

    /// Drops the entry whose running state is held at `state` (its copy failed).
    void drop_state(const void* state) {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (entries_[i].live.state_a.data() == state) {
                (void) take(i);
                return;
            }
    }

    // Reserve before allocating a snapshot. held is an incoming image removed
    // with take() but still alive during the exchange; count it against RAM too.
    // The idle slots' conversations are outside the budget: they stay.
    bool make_room(size_t incoming, size_t held = 0) {
        if (!enabled() || held > budget_ || incoming > budget_ - held) return false;
        if (budgeted_bytes() > budget_ - held - incoming) reuse_ = {};
        while (entries_.size() - slot_count_ >= slots_ || bytes_ - slot_bytes_ > budget_ - held - incoming)
            if (!evict_oldest(false)) break;
        return true;
    }

    /// An idle batch slot's conversation, out of VRAM: kept whatever the byte budget (the caller has admitted its
    /// RAM), at most `keep` of them; the longest parked leaves first (to the tier below when spilling).
    void put_slot(SavedConversation&& image, size_t keep) {
        // a chain that would drop a richer parked copy (the root the siblings borrow) parks without dropping
        if (!supersedes_richer(image.live.ids, image.live.imgs, image.checkpoints, image.cvec))
            drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.cvec);
        while (slot_count_ > 0 && slot_count_ >= keep && evict_oldest(true)) {}
        image.from_slot = true;
        const size_t n = image.bytes();
        entries_.push_back(std::move(image));
        bytes_ += n;
        slot_bytes_ += n;
        ++slot_count_;
    }

    /// With spilling on, what make_room evicts waits in take_spilled() for the tier below (the disk) instead of going.
    void set_spill(bool on) { spill_ = on; }
    std::vector<SavedConversation> take_spilled() { return std::exchange(spilled_, {}); }

    // Drop the parked entries an outgoing conversation (its live tokens and checkpoint chain) supersedes:
    // the same conversation a turn back, whose DEEPEST checkpoint the outgoing chain still holds, so all it adds
    // is the tail the client rewrote (the reply as it was generated, before the next request re-rendered it) and
    // checkpoints older than that one.  A subagent's successive turns parked one such copy each, and make_room's
    // oldest-first eviction then pushed the parent conversation out after `slots` turns.  An entry without
    // checkpoints, or whose deepest checkpoint the outgoing chain does not hold (another conversation that only
    // shares the system prompt's root with it), is kept.  Returns how many were dropped.
    size_t drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) {
        size_t dropped = 0;
        for (size_t i = 0; i < entries_.size();) {
            if (superseded_by(entries_[i], ids, images, checkpoints, cvec)) {
                SavedConversation gone = std::move(entries_[i]);
                entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
                forget(gone);
                ++dropped;
                continue;
            }
            ++i;
        }
        superseded_ += dropped;
        return dropped;
    }
    /// True when drop_superseded would drop one.  Nothing is changed.
    bool supersedes(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                    const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) const {
        return std::any_of(entries_.begin(), entries_.end(),
                           [&](const SavedConversation& e) { return superseded_by(e, ids, images, checkpoints, cvec); });
    }
    // A batch slot's chain holds the one checkpoint its admission copied in, while the main session's parked copy of
    // the same conversation keeps the whole chain - the root checkpoint among it, the one the sibling conversations
    // borrow. Parking the slot would drop that copy as superseded (the slot's chain holds its deepest checkpoint) and
    // the root with it, and every sibling would read the shared prefix again. True when drop_superseded(ids, images,
    // checkpoints, cvec) would drop an entry holding a checkpoint this chain does not. Nothing is changed.
    bool supersedes_richer(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) const {
        for (const auto& e : entries_) {
            if (!superseded_by(e, ids, images, checkpoints, cvec)) continue;
            for (const auto& c : e.checkpoints)
                if (!chain_holds(c, ids, images, checkpoints)) return true;
        }
        return false;
    }
    size_t superseded() const { return superseded_; }

    /// Whether an entry brings this conversation back with at most `tail` tokens read again: the entry holds a point
    /// that close to its end, and every checkpoint before that point. It then counts as just used.
    bool covers(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                const std::vector<ConversationCheckpoint>& checkpoints, bool cvec, int64_t tail) {
        const Match m = best(ids, images, cvec);
        if (m.tokens == 0 || (int64_t) ids.size() - m.tokens > tail) return false;
        const auto at = entries_.begin() + (std::ptrdiff_t) m.index;
        for (const auto& c : checkpoints)
            if ((int64_t) c.ids.size() <= m.tokens && !chain_holds(c, at->live.ids, at->live.imgs, at->checkpoints))
                return false;
        std::rotate(at, at + 1, entries_.end());
        return true;
    }

    // Give back reusable buffers first, then whole conversations, oldest first.
    size_t trim_to_floor(uint64_t available, uint64_t floor) {
        if (available >= floor) return 0;
        const uint64_t deficit = floor - available;
        const size_t before = bytes();
        reuse_ = {};
        while (before - bytes() < deficit && !entries_.empty())
            evict_oldest(entries_.front().from_slot);
        return before - bytes();
    }

    // Drop every parked conversation and the retained K/V buffers, to give their RAM back; returns their bytes.  With
    // spilling on, the conversations wait in take_spilled() for the tier below, as make_room's evictions do.
    size_t clear() {
        const size_t freed = bytes();
        if (spill_)
            for (auto& e : entries_) spilled_.push_back(std::move(e));
        entries_.clear();
        bytes_ = 0;
        slot_bytes_ = 0;
        slot_count_ = 0;
        reuse_ = {};
        reuse_owner_ = nullptr;
        return freed;
    }

    bool put(SavedConversation&& image, size_t held = 0) {
        const size_t n = image.bytes();
        if (!enabled() || held > budget_ || n > budget_ - held) return false;   // make_room's refusal, first
        drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.cvec);
        if (!make_room(n, held)) return false;
        image.from_slot = false;
        entries_.push_back(std::move(image));
        bytes_ += n;
        return true;
    }

private:
    // Whether the chain (its tokens and its checkpoints) holds the point `c`.
    static bool chain_holds(const ConversationCheckpoint& c, const std::vector<int32_t>& ids,
                            const std::vector<ConversationImageKey>& images,
                            const std::vector<ConversationCheckpoint>& checkpoints) {
        if (c.ids == ids && c.imgs == images) return true;
        return std::any_of(checkpoints.begin(), checkpoints.end(), [&](const ConversationCheckpoint& k) {
            return k.ids == c.ids && k.imgs == c.imgs;
        });
    }
    // Whether the chain holds `e`'s deepest checkpoint.
    static bool superseded_by(const SavedConversation& e, const std::vector<int32_t>& ids,
                              const std::vector<ConversationImageKey>& images,
                              const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) {
        const ConversationCheckpoint* deepest = nullptr;
        for (const auto& c : e.checkpoints)
            if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
        return e.cvec == cvec && deepest && !deepest->ids.empty() && chain_holds(*deepest, ids, images, checkpoints);
    }
    size_t budgeted_bytes() const { return bytes_ - slot_bytes_ + reuse_.bytes(); }
    // the bookkeeping of an entry that has left `entries_`
    void forget(const SavedConversation& e) {
        const size_t n = e.bytes();
        bytes_ -= n;
        if (e.from_slot) { slot_bytes_ -= n; --slot_count_; }
    }
    // the oldest entry of one kind (an idle slot's or a budgeted one) leaves; false when there is none
    bool evict_oldest(bool from_slot) {
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].from_slot != from_slot) continue;
            SavedConversation gone = std::move(entries_[i]);
            entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            forget(gone);
            if (spill_) spilled_.push_back(std::move(gone));
            ++evictions_;
            return true;
        }
        return false;
    }
    size_t budget_ = 0, slots_ = 0, bytes_ = 0, evictions_ = 0, superseded_ = 0;
    size_t slot_bytes_ = 0, slot_count_ = 0;
    std::deque<SavedConversation> entries_; // least recently active first
    bool spill_ = false;
    std::vector<SavedConversation> spilled_;
    ConversationKvReuse reuse_;
    const void* reuse_owner_ = nullptr;
};

} // namespace qwada::core
