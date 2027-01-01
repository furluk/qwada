// include/qwada/program/conv_cache.hpp - the conversation cache's retention policy: which checkpoint
// leaves when the cache is over its slot budget.
//
// The cache holds conversation checkpoints: snapshots of the running state (the GDN recurrence, the PLE
// history, the QSA indexer tails - `ConvCheckpoint` in src/program/serve/state.hpp) that a request resumes its prompt
// from instead of reading those tokens again.  The request path keeps only the checkpoints whose tokens
// are a prefix of the current prompt - any other checkpoint's positional cells have been overwritten,
// because the KV cache is one arena that holds one branch of history at a time - so at any moment the
// retained checkpoints are a CHAIN: sorted by length, each a prefix of the next.  That is a radix cache's
// tree collapsed onto the one branch of history the session can hold.
//
// The chain's root is therefore the deepest point every request so far has shared - in practice the end
// of the system prompt, which every new chat of the same client mounts through - and it is exactly the
// node a radix cache keeps alive while its leaves rotate.  First-in-first-out kept it only by accident of
// being first: after `prompt_cache` newer checkpoints it was gone, and the next chat read the whole
// prefix again at prefill speed.  So:
//
//   * the root is PINNED: dropping it frees one slot's ~118 MB and costs every future conversation that
//     shares the prefix a full re-read of it;
//   * every other slot rotates by least recent use.  A checkpoint's stamp advances when it is created,
//     when a new checkpoint lands on its length, and when a request mounts through it.
//
// With a budget below two slots there is no room to keep root and leaf apart, so the pin switches off and
// the oldest checkpoint leaves - the previous behaviour, one slot = the newest point only.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwada::program::conv_cache {

/// The index in `stamps` of the chain item to drop once the chain holds more than `cap` items.  `stamps`
/// are the items' last-use stamps; the caller owns the chain and erases the returned index.  Pure and
/// deterministic so conv_cache_test.cpp can walk the scenarios by hand.
inline size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap) {
    if (cap < 2 || n < 2) return 0;   // no room for root and leaf: the pin is off, the oldest leaves
    size_t v = 1;                     // the root (0) is pinned; least recent use among the rest
    for (size_t i = 2; i < n; ++i)
        if (stamps[i] < stamps[v]) v = i;
    return v;
}

constexpr int64_t kReadTail = 1024;    ///< a question behind a long text is rarely longer
constexpr int64_t kReadLeast = 3072;   ///< a checkpoint inside a read saves at least this many tokens

/// Where a read of the tokens from..end keeps the state on its way, for a later prompt that differs inside them: short of the
/// end, where a question behind a long text stands, and twice further back. None for a start too short to be worth one; they
/// lie further apart than any model's step of a read.
inline std::vector<int64_t> read_marks(int64_t from, int64_t end) {
    constexpr int64_t kApart = 33 * 1024;
    std::vector<int64_t> at;
    for (const int64_t back : {std::max<int64_t>((end - from) / 2, 2 * kApart + kReadTail), kApart + kReadTail, kReadTail})
        if (end - back - from >= kReadLeast) at.push_back(end - back);
    return at;
}

/// A checkpoint as slot_checks sees it: its tokens (0: not one of this conversation), and whether it was taken at a stride
/// inside a prompt instead of at a turn's end.
struct CheckLength {
    int64_t tokens = 0;
    bool stride = false;
};

/// The checkpoints a batch slot keeps, as indices in `checks` (-1: none): the shortest, which other conversations may share,
/// the longest, where its next turn goes on, and the one before that, where the last turn goes on when it is sent again
/// changed. A turn's end is worth more there than a longer stride, which the changed turn may not reach; the longest stride is
/// kept beside it, for a turn that changes only behind it. One at the slot's very end counts: a prompt read in its own slot
/// ends at its turn's checkpoint.
struct SlotChecks {
    int root = -1, before = -1, stride = -1, last = -1;
};
inline SlotChecks slot_checks(const CheckLength* checks, size_t n, int64_t held) {
    SlotChecks e;
    const auto ours = [&](size_t i) { return checks[i].tokens > 0 && checks[i].tokens <= held; };
    for (size_t i = 0; i < n; ++i) {
        if (!ours(i)) continue;
        if (e.last < 0 || checks[i].tokens > checks[e.last].tokens) e.last = (int) i;
        if (e.root < 0 || checks[i].tokens < checks[e.root].tokens) e.root = (int) i;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!ours(i) || (int) i == e.root || (int) i == e.last) continue;
        const bool better = e.before < 0 || (checks[i].stride != checks[e.before].stride ? !checks[i].stride
                                                                                         : checks[i].tokens > checks[e.before].tokens);
        if (better) e.before = (int) i;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!ours(i) || !checks[i].stride || (int) i == e.root || (int) i == e.last || (int) i == e.before) continue;
        if (e.stride < 0 || checks[i].tokens > checks[e.stride].tokens) e.stride = (int) i;
    }
    return e;
}

}  // namespace qwada::program::conv_cache
