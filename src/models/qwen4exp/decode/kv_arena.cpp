// src/models/qwen4exp/decode/kv_arena.cpp - the elastic KV pools.  Read the header first.
#include "qwada/models/qwen4exp/decode/kv_arena.hpp"
#include "qwada/core/vmm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <utility>

namespace qwada::core {

KvArena::~KvArena() { close(); }

bool KvArena::open(const std::vector<uint64_t>& page_bytes, int64_t pages, int64_t page_cells, std::string& err,
                   const std::vector<uint64_t>& tail_bytes, const std::vector<int64_t>& max_pages) {
    close();
    if (pages <= 0 || page_cells <= 0 || page_bytes.empty()) {
        err = "KvArena: empty layout";
        return false;
    }
    if (!vmm::supported() || (gran_ = vmm::granularity()) == 0) {
        err = "KvArena: the elastic KV needs the driver's virtual memory management, which this GPU or driver does "
              "not offer";
        return false;
    }
    pages_ = pages;
    pool_ = pages;
    page_cells_ = page_cells;
    for (size_t i = 0; i < page_bytes.size(); ++i) {
        const uint64_t pb = page_bytes[i];
        Array a;
        a.page_bytes = pb;
        a.tail_bytes = i < tail_bytes.size() ? tail_bytes[i] : 0;
        a.pool = i < max_pages.size() && max_pages[i] > 0;
        a.pages = a.pool ? std::min(max_pages[i], pages) : pages;
        a.reserved = (pb * (uint64_t) a.pages + a.tail_bytes + gran_ - 1) / gran_ * gran_;
        a.base = vmm::reserve(a.reserved);
        if (a.base == nullptr) {
            err = "KvArena: cannot reserve the address range of a KV pool";
            close();
            return false;
        }
        arrays_.push_back(a);
    }
    return true;
}

void KvArena::set_contents(size_t i, std::vector<uint8_t> bytes) {
    if (i < arrays_.size()) arrays_[i].contents = std::move(bytes);
}

void KvArena::set_pool_pages(int64_t pages) {
    pool_ = std::clamp<int64_t>(pages, 0, pages_);
    recount();
}

void KvArena::close() {
    if (!arrays_.empty()) cudaDeviceSynchronize();
    for (Array& a : arrays_) {
        for (const Extent& x : a.extents) vmm::unmap(a.base + x.off, x.bytes, x.handle);
        vmm::release_range(a.base, a.reserved);
    }
    arrays_.clear();
    cells_ = 0;
    pages_ = 0;
}

uint64_t KvArena::need(const Array& a, int64_t cells, int64_t pool) const {
    const int64_t pages = std::min<int64_t>(most(a, pool), (std::max<int64_t>(cells, 0) + page_cells_ - 1) / page_cells_);
    if (pages == 0) return 0;
    return std::min(a.reserved, ((uint64_t) pages * a.page_bytes + a.tail_bytes + gran_ - 1) / gran_ * gran_);
}

void KvArena::recount() {
    int64_t pages = pages_;
    for (const Array& a : arrays_) {
        const int64_t held = (int64_t) ((a.mapped() > a.tail_bytes ? a.mapped() - a.tail_bytes : 0) / a.page_bytes);
        if (held < most(a, pool_)) pages = std::min(pages, held);   // an array with all its pages holds none back
    }
    cells_ = pages * page_cells_;
}

bool KvArena::tell(int64_t cells, std::string& err) {
    if (!resized_) return true;
    resized_(std::min(pool_, cells / page_cells_));
    const cudaError_t status = cudaStreamSynchronize(nullptr);
    if (status == cudaSuccess) return true;
    err = std::string("resizing the KV pools failed: ") + cudaGetErrorString(status);
    return false;
}

uint64_t KvArena::mapped_bytes() const {
    uint64_t b = 0;
    for (const Array& a : arrays_) b += a.mapped();
    return b;
}

uint64_t KvArena::bytes_for(int64_t cells, int64_t pool_pages) const {
    uint64_t b = 0;
    for (const Array& a : arrays_) b += need(a, cells, pool_pages);
    return b;
}

uint64_t KvArena::grow_bytes(int64_t cells) const {
    uint64_t b = 0;
    for (const Array& a : arrays_) b += std::max(need(a, cells), a.mapped()) - a.mapped();
    return b;
}

bool KvArena::map(int64_t cells, std::string& err, bool* oom, vmm::Transfer* pages) {
    return map_all({this}, cells, err, oom, pages);
}

bool KvArena::map_all(const std::vector<KvArena*>& arenas, int64_t cells, std::string& err,
                      bool* oom, vmm::Transfer* pages) {
    if (oom) *oom = false;
    // Finish the virtual memory changes before queuing any writes. Consecutive granules in an array
    // need only one fill, even when each came from a different expert segment.
    std::vector<Fill> fills;
    bool complete = true;
    for (KvArena* a : arenas) {
        if (!a->extend(cells, fills, oom, pages)) {
            complete = false;
            break;
        }
    }
    cudaError_t status = cudaSuccess;
    bool queued = false;
    for (const Fill& f : fills) {
        const Array& a = *f.array;
        const uint64_t end = a.mapped();
        if (end == f.start) continue;
        const uint64_t copy_end = std::clamp<uint64_t>(a.contents.size(), f.start, end);
        queued = true;
        if (copy_end > f.start)
            status = cudaMemcpyAsync(a.base + f.start, a.contents.data() + f.start, (size_t) (copy_end - f.start),
                                     cudaMemcpyHostToDevice, nullptr);
        if (status == cudaSuccess && copy_end < end)
            status = cudaMemsetAsync(a.base + copy_end, 0, (size_t) (end - copy_end), nullptr);
        if (status != cudaSuccess) break;
    }
    // A retry skips already mapped bytes. They must be ready even when a later allocation failed.
    if (queued) {
        const cudaError_t done = cudaStreamSynchronize(nullptr);
        if (status == cudaSuccess) status = done;
    }
    if (status != cudaSuccess) {
        if (oom) *oom = false;
        err = std::string("zeroing new KV pages failed: ") + cudaGetErrorString(status);
        return false;
    }
    if (!fills.empty())
        for (KvArena* a : arenas)
            if (!a->tell(a->cells_, err)) return false;
    if (!complete) err = "the driver has no VRAM for the KV pools";
    return complete;
}

bool KvArena::extend(int64_t cells, std::vector<Fill>& fills, bool* oom, vmm::Transfer* pages) {
    for (Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        uint64_t cut = a.mapped(), boundary = cut;
        if (want > cut) fills.push_back({&a, cut});
        for (uint64_t at = a.mapped(); at < want; at = a.mapped()) {
            // this mapping ends at the first grid line past `at`; lines finer than a page are a page apart
            if (at == boundary) {
                cut = at;
                boundary = want;
                const int64_t step = extent_cells_ > 0 ? std::max(extent_cells_, page_cells_) : 0;
                for (int64_t c = step; c > 0 && c < max_cells(); c += step)
                    if (need(a, c) > at) { boundary = std::min(boundary, need(a, c)); break; }
            }
            const uint64_t end = pages && pages->bytes() ? at + gran_ : boundary;
            const unsigned long long h = vmm::map(a.base + at, end - at, oom, pages);
            if (h == 0) {
                (void) cudaGetLastError();
                recount();
                return false;
            }
            a.extents.push_back({at, end - at, h, cut});
        }
    }
    recount();
    return true;
}

bool KvArena::unmap(int64_t cells, std::string& err, vmm::Transfer* pages) {
    bool synced = false;
    return trim(cells, err, pages, synced);
}

bool KvArena::unmap_all(const std::vector<KvArena*>& arenas, int64_t cells, std::string& err, vmm::Transfer* pages) {
    bool synced = false;
    for (KvArena* a : arenas)
        if (!a->trim(cells, err, pages, synced)) return false;
    return true;
}

bool KvArena::trim(int64_t cells, std::string& err, vmm::Transfer* pages, bool& synced) {
    const bool cuts = std::any_of(arrays_.begin(), arrays_.end(), [&](const Array& a) {
        return !a.extents.empty() && a.extents.back().cut >= need(a, cells);
    });
    if (!cuts) return true;
    // nothing may name a page once its memory goes
    if (!tell(std::min(cells_, (cells + page_cells_ - 1) / page_cells_ * page_cells_), err)) return false;
    for (Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        while (!a.extents.empty() && a.extents.back().cut >= want) {
            if (!synced) {
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    err = std::string("the device failed before the KV pools shrank: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                synced = true;
            }
            const Extent x = a.extents.back();
            if (!vmm::unmap(a.base + x.off, x.bytes, x.handle, pages)) {
                recount();
                err = "the driver refused to release a KV pool mapping";
                return false;
            }
            a.extents.pop_back();
        }
    }
    recount();
    return tell(cells_, err);
}

}  // namespace qwada::core
