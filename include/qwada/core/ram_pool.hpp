// include/qwada/core/ram_pool.hpp - a fixed amount of pinned RAM shared by address ranges that hold it by turns.
//
// A range is reserved for the most it may ever hold and its address never changes, so captured graphs and kernel
// arguments may point into it.  Its first `backed` bytes are RAM from the pool, readable by the CPU and the device; one
// placeholder granule of VRAM stands behind every granule past them, so a kernel that writes there does no harm and
// what it writes means nothing.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace qwada::core {

class RamPool {
public:
    RamPool() = default;
    ~RamPool();
    RamPool(const RamPool&) = delete;
    RamPool& operator=(const RamPool&) = delete;

    /// Pins `bytes` of RAM (rounded up to whole granules) for the current device.  False with `err` when the driver
    /// cannot back an address range with RAM, or not with that much.
    bool open(uint64_t bytes, std::string& err);
    bool valid() const { return granule_ != 0; }
    uint64_t granule() const { return granule_; }
    uint64_t bytes() const { return total_; }
    uint64_t free_bytes() const { return free_.size() * granule_; }

    class Range {
    public:
        Range() = default;
        ~Range() { close(); }
        Range(const Range&) = delete;
        Range& operator=(const Range&) = delete;
        /// Reserves room for `bytes`, none of it backed.
        bool open(RamPool& pool, uint64_t bytes, std::string& err);
        void close();
        uint8_t* data() const { return base_; }
        uint64_t backed() const { return pieces_.size() * (pool_ ? pool_->granule_ : 0); }
        /// The pool's bytes that backing the first `bytes` takes.
        uint64_t need(uint64_t bytes) const;
        /// Backs exactly the granules of the first `bytes` bytes: takes the missing ones from the pool, returns the
        /// others.  Nothing on the device may use the granules that change hands.  False with `err` when the pool has
        /// too few left (nothing changed) or the driver failed.
        bool resize(uint64_t bytes, std::string& err);

    private:
        RamPool* pool_ = nullptr;
        uint8_t* base_ = nullptr;
        uint64_t reserved_ = 0;
        std::vector<unsigned long long> pieces_;   // from the front
    };

private:
    void close();
    uint64_t granule_ = 0, total_ = 0;
    unsigned long long placeholder_ = 0;
    std::vector<unsigned long long> free_;
};

}  // namespace qwada::core
