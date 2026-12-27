// src/models/mistral5/cells.hpp - the slots' cells: every position's key/value rows in one range of addresses and its indexer
// keys in another, each slot at its own place in both. Only the granules a conversation has reached are backed by VRAM; the
// addresses never move, so the captured graphs stay valid.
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
    /// The VRAM behind a slot's first `positions`, and what the slot holds now.
    uint64_t bytes(int64_t positions) const;
    uint64_t held(int slot) const;
    /// Backs the slot's first `positions` and no more, out of `pages` first and into them. No work may use what it gives up.
    /// After a failure the slot keeps what it has by then.
    bool resize(int slot, int64_t positions, core::vmm::Transfer& pages, std::string& err);

private:
    struct Part {
        uint8_t* base = nullptr;
        int64_t cell = 0;                                     // a position's bytes
        std::vector<std::vector<unsigned long long>> pages;   // [slot] the granules behind it, from its first on
    };
    size_t count(const Part& p, int64_t positions) const;

    Part part_[2];
    int slots_ = 0;
    int64_t context_ = 0, stride_ = 0;
    uint64_t granule_ = 0;
};

}  // namespace qwada::models::mistral5
