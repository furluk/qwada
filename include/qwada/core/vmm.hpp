// include/qwada/core/vmm.hpp - the driver's virtual memory management, looked up through the runtime.
//
// One reserved address range, backed piece by piece by physical allocations that can be unmapped and mapped again
// while every address in the range stays the same.  The expert cache's segments and the elastic KV pools both use
// it: captured graphs and kernel arguments hold addresses into these ranges, so only the backing moves.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwada::core::vmm {

/// Whether the current device supports virtual memory management (and the driver entry points were found).
bool supported();
/// The allocation granularity of the current device (every size and offset below is a multiple of it); 0 on failure.
uint64_t granularity();
/// Reserves `bytes` of address space (a multiple of the granularity); null on failure.
uint8_t* reserve(uint64_t bytes);
void release_range(uint8_t* va, uint64_t bytes);
/// Carries unmapped physical granules between two arenas on one device for a single resize.
/// Unused allocations are returned to the driver, including on intermediate failures.
class Transfer {
public:
    Transfer(uint64_t granule, uint64_t limit);
    ~Transfer();
    Transfer(const Transfer&) = delete;
    Transfer& operator=(const Transfer&) = delete;
    uint64_t bytes() const { return handles_.size() * granule_; }
    uint64_t reused() const { return reused_; }
    void clear();

private:
    friend unsigned long long map(uint8_t*, uint64_t, bool*, Transfer*);
    friend bool unmap(uint8_t*, uint64_t, unsigned long long, Transfer*);
    uint64_t granule_, limit_, reused_ = 0;
    int device_ = -1;
    std::vector<unsigned long long> handles_;
};

/// Backs the range with a transferred granule when available, otherwise a fresh allocation.
/// Returns the handle (0 on failure: nothing is left mapped).
unsigned long long map(uint8_t* va, uint64_t bytes, bool* oom = nullptr, Transfer* pages = nullptr);
/// Unmaps what `map` mapped there and transfers or frees its physical memory.  The caller has made sure no work reads it.
bool unmap(uint8_t* va, uint64_t bytes, unsigned long long handle, Transfer* pages = nullptr);

/// The same by single steps, for memory that one owner maps at several places: VRAM of the current device, or pinned RAM.
enum class Place { device, host };
/// Whether the current device can map pinned RAM into a reserved range.
bool host_supported();
/// A physical allocation of `bytes` (0 on failure); `release` frees it once nothing maps it.
unsigned long long create(uint64_t bytes, Place place);
void release(unsigned long long handle);
/// Maps the whole allocation at `va`, not yet accessible.
bool map_at(uint8_t* va, uint64_t bytes, unsigned long long handle);
/// Lets the current device read and write the mappings of a range, and the CPU too when they are RAM.
bool allow(uint8_t* va, uint64_t bytes, Place place);
/// Unmaps one mapping and keeps its allocation.
bool unmap_at(uint8_t* va, uint64_t bytes);

}  // namespace qwada::core::vmm
