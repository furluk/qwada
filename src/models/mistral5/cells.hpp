// src/models/mistral5/cells.hpp - the slots' cells: every position's key/value rows in one range of addresses and its indexer
// keys in another, each slot at its own place in both. Only the granules a conversation has reached are backed by VRAM; the
// addresses never move, so the captured graphs stay valid. A granule of key/value rows may lie in pinned RAM instead, where
// the card reads the few rows its attention picks.
#pragma once

#include "qwada/core/vmm.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace qwada::models::mistral5 {

class Cells {
public:
    Cells() = default;
    ~Cells();
    Cells(const Cells&) = delete;
    Cells& operator=(const Cells&) = delete;

    /// Reserves the ranges for `slots` conversations of `context` positions; nothing is backed yet. A driver without virtual
    /// memory management gets every cell backed at once.
    bool open(int slots, int64_t context, int64_t value_bytes, int64_t key_bytes, std::string& err);
    /// Pins `bytes` of RAM that the slots' key/value rows share.
    bool open_ram(uint64_t bytes, std::string& err);
    bool elastic() const { return granule_ > 0; }
    uint64_t granule() const { return granule_; }

    /// Slot s's position p is cell s * stride() + p of both ranges.
    int64_t stride() const { return stride_; }
    uint8_t* values() const { return part_[0].base; }
    uint8_t* keys() const { return part_[1].base; }
    int64_t value_bytes() const { return part_[0].cell; }
    int64_t key_bytes() const { return part_[1].cell; }

    /// The slot's positions that are backed.
    int64_t backed(int slot) const;
    /// The granules behind a slot's first `positions`, those it has, and those of them in VRAM.
    size_t granules(int64_t positions) const;
    size_t rows(int64_t positions) const { return granule_ ? count(part_[0], positions) : 0; }
    size_t granules_of(int slot) const { return part_[0].pages[(size_t) slot].size() + part_[1].pages[(size_t) slot].size(); }
    size_t on_card(int slot) const { return granules_of(slot) - ram_of(slot); }
    /// Backs the slot's first `positions` and no more, new granules in VRAM, but the first `ram` new ones of key/value rows (at
    /// most ram_free()) in RAM. The VRAM comes out of `pages` first, and what the slot gives up goes there. No work may use the
    /// slot. After a failure it keeps what it has by then.
    bool resize(int slot, int64_t positions, core::vmm::Transfer& pages, std::string& err, size_t ram = 0);

    // ---- the slot's granules of key/value rows, by number from its position 0
    size_t rows_of(int slot) const { return part_[0].pages[(size_t) slot].size(); }
    /// Those that hold only positions before p, and those that hold any.
    size_t whole_before(int64_t p) const { return granule_ ? (size_t) ((uint64_t) (p * part_[0].cell) / granule_) : 0; }
    size_t any_before(int64_t p) const { return granule_ ? (size_t) (((uint64_t) (p * part_[0].cell) + granule_ - 1) / granule_) : 0; }
    bool in_ram(int slot, size_t i) const { return i < ram_[(size_t) slot].size() && ram_[(size_t) slot][i] >= 0; }
    size_t ram_of(int slot) const;
    bool has_ram() const { return ram_base_ != nullptr; }
    size_t ram_free() const { return ram_unused_.size(); }
    /// Granules out to RAM (at most ram_free()), their VRAM into `pages`; or back to VRAM taken from there, those from `kept` on
    /// without what they hold. `stream` is idle, and is again after it.
    bool to_ram(int slot, const std::vector<size_t>& which, core::vmm::Transfer& pages, void* stream, std::string& err);
    bool to_card(int slot, const std::vector<size_t>& which, size_t kept, core::vmm::Transfer& pages, void* stream, std::string& err);

    /// Copies to or from cells, wherever they lie: on `stream`, or at once without one.
    bool copy(void* to, const void* from, size_t n, void* stream) const;

private:
    struct Part {
        uint8_t* base = nullptr;
        int64_t cell = 0;                                     // a position's bytes
        std::vector<std::vector<unsigned long long>> pages;   // [slot] the granules behind it, from its first on
    };
    size_t count(const Part& p, int64_t positions) const;
    uint8_t* at(int slot, size_t i) const { return values() + (size_t) slot * (size_t) (stride_ * part_[0].cell) + i * granule_; }
    void drop_ram(int slot, size_t i);
    size_t even(const void* p) const;

    Part part_[2];
    int slots_ = 0;
    int64_t context_ = 0, stride_ = 0;
    uint64_t granule_ = 0;
    // the pinned RAM: its granules mapped for good in a range of their own, and behind the slots' rows while they hold any
    uint8_t* ram_base_ = nullptr;
    std::vector<unsigned long long> ram_pages_;
    std::vector<int> ram_unused_;
    std::vector<std::vector<int>> ram_;   // [slot][granule] its RAM granule, -1 in VRAM (or past the end)
};

}  // namespace qwada::models::mistral5
