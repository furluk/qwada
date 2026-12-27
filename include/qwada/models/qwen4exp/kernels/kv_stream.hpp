// include/qwada/models/qwen4exp/kernels/kv_stream.hpp - KV streaming for the QSA layers.
//
// A streamed QSA layer keeps its AUTHORITATIVE K/V in pinned, device-mapped host memory, laid out exactly as a
// fully resident pool with the identity page table would be. VRAM holds a pool of `n_slots` pages (one page =
// `page_size` = 4 cells = one indexer block, all KV heads, K and V: 4,224 B in int8), and the page table becomes a
// RESIDENCY MAP: `page_table[block]` is the slot holding that block, or -1.
//
// Every reader (`qsa_decode_attn_*`, `kv_gather_*`) is unchanged: it goes through the page table as before. What
// changes is that after the selection and before the attention, `kv_stream_resolve` makes every block the
// selection names resident - on device, inside the captured graphs:
//   1. one block of 1,024 threads walks the selected ids: a resident block gets this call's epoch and its clock
//      reference bit, a missing block is claimed once (page_table -1 -> -2) into a miss list;
//   2. the same block picks one victim slot per miss with a CLOCK sweep (second chance) that never takes a slot
//      this call uses, re-points the page table (old block -> -1, new block -> slot);
//   3. a copy kernel reads the missed blocks from the host copy (zero-copy, over PCIe) into their slots.
// Writers (`kv_append_*`) write the host copy always, and the slot only if the block is resident, so the slots
// never go stale and nothing needs invalidating - not after a rejected draft, not on a conversation-cache resume.
//
// A RING (the MTP drafter, which only ever reads its last `window` cells) uses the same host copy with a static
// table `block -> block % n_slots` and no resolve: the ring is refilled from the host copy on a resume.
#pragma once

#include "qwada/models/qwen4exp/kernels/qsa.hpp"
#include "qwada/models/qwen4exp/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace qwada::kernels {

/// The host copy of one layer's K/V: device-mapped pointers (UVA) into pinned memory, identity layout
/// `[block][kv_head][page_size][head_dim]`. All null when the layer is fully resident.
struct KvHostPools {
    uint16_t* k_pool = nullptr;   ///< fp16 mode
    uint16_t* v_pool = nullptr;
    int8_t* k_q = nullptr;        ///< int8 mode: codes
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;  ///< int8 mode: fp16 scale per 64 values
    uint16_t* v_scale = nullptr;
    uint8_t* k_q4 = nullptr;      ///< q4_0 mode (kv_q4.hpp): block_q4_0 codes, 144 B per cell and head
    uint8_t* v_q4 = nullptr;
    bool present() const { return k_pool != nullptr || k_q != nullptr || k_q4 != nullptr; }
};

/// The KV storage format, for the functions below that move whole blocks (`fmt`): fp16, int8 (+ scales), q4_0.
/// (A bool `int8` argument still reads as kKvF16 / kKvInt8.)
enum KvFormat : int { kKvF16 = 0, kKvInt8 = 1, kKvQ4 = 2 };

/// The residency map of a streamed layer, all device memory at fixed addresses (the graphs bake them in).
struct KvStreamMap {
    int32_t* page_table = nullptr;  ///< (n_blocks,) block -> slot, or -1
    int32_t* slot_block = nullptr;  ///< (n_slots,) slot -> block, or -1
    int32_t* slot_stamp = nullptr;  ///< (n_slots,) the resolve epoch that last used the slot
    int32_t* slot_ref = nullptr;    ///< (n_slots,) clock reference bit
    int32_t* ctl = nullptr;         ///< kKvCtlInts: epoch, hand, misses of the last call, overflow, u64 counters
    int32_t* miss_block = nullptr;  ///< (n_miss,)
    int32_t* miss_slot = nullptr;   ///< (n_miss,)
    int64_t n_miss = 0;             ///< at least the blocks one call can name
    int64_t n_blocks = 0;
    int64_t n_slots = 0;            ///< the slots the arrays hold; the resolve uses the first ctl[kKvCtlLive]
};

inline constexpr int kKvCtlInts = 16;   ///< [0] epoch [1] hand [2] misses [3] overflow; u64 at [4] misses, [6] lookups, [8] calls
inline constexpr int kKvCtlLive = 10;   ///< ctl index of the live slot count
/// The fewest slots a streamed map may have: one step of the resolve's clock sweep (one thread per slot).
inline constexpr int64_t kKvStreamMinSlots = 1024;
/// More blocks than a window's selections of one layer can name.
inline constexpr int64_t kKvStreamMaxMisses = 16384;
/// Bytes of the map's arrays besides the page table (which the state already has): 3 per-slot ints, 2 per miss, ctl.
inline uint64_t kv_stream_map_bytes(int64_t n_slots) {
    return (uint64_t) n_slots * 4 * 3 + (uint64_t) (n_slots < kKvStreamMaxMisses ? n_slots : kKvStreamMaxMisses) * 4 * 2 +
           kKvCtlInts * 4;
}

/// Every block evicted: page table all -1, slots free, counters zero. The live slot count stays.
void kv_stream_reset(const KvStreamMap& m, void* stream);

/// The resolve uses the first `live` slots from now on (kKvStreamMinSlots to n_slots, or none while nothing reads). The blocks in the slots past them
/// leave the page table, so once `stream` has run this their memory may go: the host copy has every cell. A map is
/// reset and sized once before its first use.
void kv_stream_resize(const KvStreamMap& m, int64_t live, void* stream);

/// Blocks [b0, b1) sit in the slots of their own numbers from now on. The slots are live and empty and the blocks not
/// resident (a map just reset, or slots a resize just added); the caller puts the blocks' cells there before a reader
/// names them.
void kv_stream_claim(const KvStreamMap& m, int64_t b0, int64_t b1, void* stream);
/// Whether a captured kernel node runs one of the resolve's kernels (cudaKernelNodeParams::func). A window whose blocks
/// are all resident already does without them.
bool kv_stream_resolves(const void* func);

/// Make every block named by the selections of `n_q` queries resident (ids [n_q][cap], width from
/// steps[q * kStepCount + kStepWidth]). Capturable. `n_slots` must hold the distinct blocks of one call
/// (n_q x (cap / page_size + 2)); a call that cannot sets ctl[3] (see `kv_stream_counters`).
void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream);

/// The static ring table `block -> block % n_slots`.
void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream);

/// Copy blocks [b0, b1) of the host copy into the pool pages `page_table` names (host-side table `phys(b)`
/// computed as `b % n_slots`: the ring restore). Not capturable.
void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream);

/// The reverse of kv_ring_restore: the ring pages of blocks [b0, b1) (`b % n_slots`, at most n_slots blocks) into
/// the host copy. Not capturable.
void kv_ring_save(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1, int64_t n_slots,
                  const QsaShapes& s, void* stream);

/// Copy blocks [first, n_blocks) of the host copy into the same places of an identity-layout pool: the prompt path's
/// staging of one layer, a streamed pool that takes a whole conversation. Not capturable (DMA).
void kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream, int64_t first = 0);

/// The reverse: blocks [first, n_blocks) of an identity-layout pool into the same places of the host copy. Not capturable.
void kv_stage_to_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                      const QsaShapes& s, void* stream, int64_t first = 0);

struct KvStreamCounters {
    uint64_t misses = 0, lookups = 0, calls = 0;
    bool overflow = false;
};
/// Synchronous read of the counters (debug and the end-of-request summary).
KvStreamCounters kv_stream_counters(const KvStreamMap& m);

/// Bytes of one block (page) of K and V together.
uint64_t kv_block_bytes(const QsaShapes& s, int fmt);

}  // namespace qwada::kernels
