// src/core/ram_pool.cpp - the shared pinned RAM.  Read the header first.
#include "qwada/core/ram_pool.hpp"
#include "qwada/core/vmm.hpp"

#include <algorithm>

namespace qwada::core {

RamPool::~RamPool() { close(); }

void RamPool::close() {
    for (const auto h : free_) vmm::release(h);
    free_.clear();
    if (placeholder_ != 0) vmm::release(placeholder_);
    placeholder_ = 0;
    granule_ = total_ = 0;
}

bool RamPool::open(uint64_t bytes, std::string& err) {
    close();
    const uint64_t g = vmm::supported() && vmm::host_supported() ? vmm::granularity() : 0;
    if (g == 0) {
        err = "this driver cannot back an address range with pinned RAM";
        return false;
    }
    granule_ = g;
    const uint64_t n = (bytes + g - 1) / g;
    bool ok = (placeholder_ = vmm::create(g, vmm::Place::device)) != 0;
    for (uint64_t i = 0; ok && i < n; ++i) {
        const unsigned long long h = vmm::create(g, vmm::Place::host);
        if (h != 0) free_.push_back(h);
        else ok = false;
    }
    // a granule's first mapping pins its pages, which takes far longer than any later one
    if (ok && n > 0) {
        uint8_t* va = vmm::reserve(n * g);
        uint64_t at = 0;
        ok = va != nullptr;
        for (; ok && at < n; ++at)
            if (!vmm::map_at(va + at * g, g, free_[(size_t) at])) { ok = false; break; }
        ok = ok && vmm::allow(va, n * g, vmm::Place::host);
        for (uint64_t i = 0; i < at; ++i) vmm::unmap_at(va + i * g, g);
        vmm::release_range(va, n * g);
    }
    if (!ok) {
        err = "cannot pin " + std::to_string(bytes >> 20) + " MiB of RAM";
        close();
        return false;
    }
    total_ = n * g;
    return true;
}

uint64_t RamPool::Range::need(uint64_t bytes) const {
    if (pool_ == nullptr) return 0;
    const uint64_t g = pool_->granule_;
    return std::min(reserved_, (bytes + g - 1) / g * g);
}

bool RamPool::Range::open(RamPool& pool, uint64_t bytes, std::string& err) {
    close();
    const uint64_t g = pool.granule_;
    reserved_ = (bytes + g - 1) / g * g;
    base_ = vmm::reserve(reserved_);
    if (base_ == nullptr) {
        reserved_ = 0;
        err = "cannot reserve an address range";
        return false;
    }
    uint64_t at = 0;
    bool ok = true;
    for (; ok && at < reserved_; at += g)
        if (!vmm::map_at(base_ + at, g, pool.placeholder_)) { ok = false; break; }
    if (ok && vmm::allow(base_, reserved_, vmm::Place::device)) {
        pool_ = &pool;
        return true;
    }
    for (uint64_t i = 0; i < at; i += g) vmm::unmap_at(base_ + i, g);
    vmm::release_range(base_, reserved_);
    base_ = nullptr;
    reserved_ = 0;
    err = "cannot map an address range";
    return false;
}

void RamPool::Range::close() {
    if (pool_ == nullptr) return;
    const uint64_t g = pool_->granule_;
    for (uint64_t at = 0; at < reserved_; at += g) vmm::unmap_at(base_ + at, g);
    pool_->free_.insert(pool_->free_.end(), pieces_.begin(), pieces_.end());
    pieces_.clear();
    vmm::release_range(base_, reserved_);
    pool_ = nullptr;
    base_ = nullptr;
    reserved_ = 0;
}

bool RamPool::Range::resize(uint64_t bytes, std::string& err) {
    if (pool_ == nullptr) { err = "no address range"; return false; }
    const uint64_t g = pool_->granule_;
    const size_t want = (size_t) (need(bytes) / g), had = pieces_.size();
    if (want == had) return true;
    if (want > had && pool_->free_.size() < want - had) {
        err = "the shared RAM is full";
        return false;
    }
    const size_t lo = std::min(want, had), hi = std::max(want, had);
    bool ok = true;
    for (size_t i = lo; i < hi; ++i) ok = vmm::unmap_at(base_ + i * g, g) && ok;
    if (want > had) {
        for (size_t i = lo; i < hi; ++i) {
            pieces_.push_back(pool_->free_.back());
            pool_->free_.pop_back();
            ok = vmm::map_at(base_ + i * g, g, pieces_.back()) && ok;
        }
    } else {
        for (size_t i = lo; i < hi; ++i) ok = vmm::map_at(base_ + i * g, g, pool_->placeholder_) && ok;
        pool_->free_.insert(pool_->free_.end(), pieces_.begin() + (std::ptrdiff_t) want, pieces_.end());
        pieces_.resize(want);
    }
    ok = ok && vmm::allow(base_ + lo * g, (hi - lo) * g, want > had ? vmm::Place::host : vmm::Place::device);
    if (!ok) err = "the driver refused to remap an address range";
    return ok;
}

}  // namespace qwada::core
