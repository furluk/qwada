#pragma once

#include "dflash2_kernels.hpp"
#include "qwada/core/vmm.hpp"
#include "qwada/models/qwen4exp/decode/kv_arena.hpp"

namespace qwada::core::dflash2 {

constexpr size_t feature_bytes = (size_t) W * H * taps * sizeof(uint16_t);

// Only the last layer needs the complete prefix. Its partial sums can share storage with the prefill taps.
struct DmtpContext {
    static constexpr int page = 2 * W;
    static constexpr int max_positions = 262144;
    int limit = 0, cap = 0, initial = 0;
    bool active = true;
    KvArena arena;
    uint64_t budget = UINT64_MAX;
    int64_t asked = 0;   // a grant was asked for up to these cells

    uint64_t backing(int64_t cells) const {
        return arena.mapped_bytes() + (active ? arena.grow_bytes(std::min<int64_t>(cells, limit)) : 0);
    }

    // Even a short proposal evaluates all query rows.
    bool fits(int64_t next) const { return next >= 0 && next <= limit - B; }

    // `with_taps`: back enough partial sums from the start to hold the prefill taps.
    bool open(int target, int64_t positions, std::string& err, bool with_taps = true) {
        if (target <= 0 || positions <= 0) {
            err = "invalid DMTP context size";
            return false;
        }
        limit = (int) std::min<int64_t>({target, positions, max_positions});
        constexpr size_t kv_bytes = page * dmtp_kv * sizeof(uint16_t);
        const size_t tail = attention_workspace(dmtp_dim, 0) * sizeof(float);
        const size_t partial = attention_workspace(dmtp_dim, page) * sizeof(float) - tail;
        initial = with_taps ? (int) ((feature_bytes - tail + partial - 1) / partial) * page : page;
        if (limit <= initial || !vmm::supported()) {
            cap = initial = limit;
            return true;
        }
        if (!arena.open({kv_bytes, kv_bytes, partial}, (limit + page - 1) / page, page, err, {0, 0, tail}))
            return false;
        return resize(initial, err);
    }

    bool resize(int64_t cells, std::string& err) {
        if (!arena.valid()) return true;
        cells = std::clamp<int64_t>(cells, initial, limit);
        if (cells > cap && arena.mapped_bytes() + arena.grow_bytes(cells) > budget) {
            err = "DMTP prefix exceeds its VRAM budget";
            return false;
        }
        const bool ok = cells > cap ? arena.map(cells, err) : arena.unmap(cells, err);
        cap = (int) std::min<int64_t>(limit, arena.cells());
        return ok && cap >= cells;
    }
};

}  // namespace qwada::core::dflash2
