// src/models/mistral5/cells.cpp - see cells.hpp.
#include "models/mistral5/cells.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <utility>

namespace qwada::models::mistral5 {
namespace vmm = core::vmm;

namespace {
constexpr int64_t kCellAlign = 16;   // a cell's bytes are a multiple of it
}

Cells::~Cells() {
    for (const Kind k : {kRows, kKeys}) {
        Part& p = part_[k];
        if (!p.base) continue;
        if (!granule_) {
            cudaFree(p.base);
            continue;
        }
        const uint64_t slot = (uint64_t) (stride_ * p.cell);
        for (size_t s = 0; s < p.pages.size(); ++s)
            for (size_t i = 0; i < p.pages[s].size(); ++i) {
                if (in_ram((int) s, k, i)) vmm::unmap_at(p.base + s * slot + i * granule_, granule_);
                else vmm::unmap(p.base + s * slot + i * granule_, granule_, p.pages[s][i]);
            }
        vmm::release_range(p.base, slot * (uint64_t) slots_);
    }
    if (!ram_base_) return;
    for (size_t i = 0; i < ram_pages_.size(); ++i) vmm::unmap_at(ram_base_ + i * granule_, granule_), vmm::release(ram_pages_[i]);
    vmm::release_range(ram_base_, ram_pages_.size() * granule_);
}

bool Cells::open(int slots, int64_t context, int64_t value_bytes, int64_t key_bytes, std::string& err) {
    slots_ = slots, context_ = stride_ = context;
    part_[0].cell = value_bytes, part_[1].cell = key_bytes;
    granule_ = vmm::supported() ? vmm::granularity() : 0;
    if (granule_) {   // no granule holds cells of two slots
        const int64_t step = (int64_t) granule_ / kCellAlign;
        stride_ = (context + step - 1) / step * step;
    }
    for (Part& p : part_) {
        const uint64_t all = (uint64_t) stride_ * (uint64_t) p.cell * (uint64_t) slots;
        p.pages.resize((size_t) slots), p.ram.resize((size_t) slots);
        if (granule_) p.base = vmm::reserve(all);
        else if (cudaMalloc((void**) &p.base, all) != cudaSuccess) cudaGetLastError(), p.base = nullptr;
        if (p.base) continue;
        err = "--max-context " + std::to_string(context) + " needs " + std::to_string(all >> 20) + " MiB of " +
              (granule_ ? "address space" : "VRAM") + " for the slots' caches";
        return false;
    }
    return true;
}

bool Cells::open_ram(uint64_t bytes, std::string& err) {
    const size_t n = granule_ && vmm::host_supported() ? (size_t) (bytes / granule_) : 0;
    bool ok = n > 0 && (ram_base_ = vmm::reserve(n * granule_));
    while (ok && ram_pages_.size() < n) {
        const unsigned long long h = vmm::create(granule_, vmm::Place::host);
        ok = h && vmm::map_at(ram_base_ + ram_pages_.size() * granule_, granule_, h);
        if (ok) ram_pages_.push_back(h);
        else if (h) vmm::release(h);
    }
    if (!ok || !vmm::allow(ram_base_, n * granule_, vmm::Place::host)) {
        err = "cannot pin " + std::to_string(bytes >> 20) + " MiB of RAM for the slots' caches";
        return false;
    }
    for (size_t i = n; i-- > 0;) ram_unused_.push_back((int) i);
    return true;
}

size_t Cells::ram_of(int slot, Kind k) const {
    const std::vector<int>& r = part_[k].ram[(size_t) slot];
    return (size_t) std::count_if(r.begin(), r.end(), [](int i) { return i >= 0; });
}

void Cells::drop_ram(int slot, Kind k, size_t i) {
    int& r = part_[k].ram[(size_t) slot][i];
    ram_unused_.push_back(std::exchange(r, -1));
}

// The copies go through the RAM's own range, so a granule is whole on one side before it changes places.
bool Cells::to_ram(int slot, Kind kind, const std::vector<size_t>& which, vmm::Transfer& pages, void* stream, std::string& err) {
    std::vector<int>& ram = part_[kind].ram[(size_t) slot];
    std::vector<unsigned long long>& have = part_[kind].pages[(size_t) slot];
    ram.resize(std::max(ram.size(), have.size()), -1);
    const size_t n = which.size();
    const std::vector<int> to(ram_unused_.end() - (std::ptrdiff_t) n, ram_unused_.end());
    for (size_t k = 0; k < n; ++k)
        cudaMemcpyAsync(ram_base_ + (size_t) to[k] * granule_, at(slot, kind, which[k]), granule_, cudaMemcpyDefault, (cudaStream_t) stream);
    bool ok = cudaStreamSynchronize((cudaStream_t) stream) == cudaSuccess;
    ram_unused_.resize(ram_unused_.size() - n);
    for (size_t k = 0; ok && k < n; ++k) {
        uint8_t* const p = at(slot, kind, which[k]);
        ok = vmm::unmap(p, granule_, have[which[k]], &pages) && vmm::map_at(p, granule_, ram_pages_[(size_t) to[k]]) &&
             vmm::allow(p, granule_, vmm::Place::host);
        have[which[k]] = 0;
        ram[which[k]] = to[k];
    }
    if (!ok) err = "moving a slot's cells to RAM failed";
    return ok;
}

bool Cells::to_card(int slot, Kind kind, const std::vector<size_t>& which, size_t kept, vmm::Transfer& pages, void* stream, std::string& err) {
    Part& part = part_[kind];
    const std::vector<int>& ram = part.ram[(size_t) slot];
    bool ok = true;
    std::vector<size_t> moved;
    for (const size_t i : which) {
        uint8_t* const p = at(slot, kind, i);
        ok = vmm::unmap_at(p, granule_) && (part.pages[(size_t) slot][i] = vmm::map(p, granule_, nullptr, &pages));
        if (!ok) break;
        if (i < kept) cudaMemcpyAsync(p, ram_base_ + (size_t) ram[i] * granule_, granule_, cudaMemcpyDefault, (cudaStream_t) stream);
        moved.push_back(i);
    }
    ok = cudaStreamSynchronize((cudaStream_t) stream) == cudaSuccess && ok;
    for (const size_t i : moved) drop_ram(slot, kind, i);
    if (!ok) cudaGetLastError(), err = "moving a slot's cells to VRAM failed";
    return ok;
}

// The bytes from p on that lie on one side, VRAM or RAM.
size_t Cells::even(const void* p) const {
    for (const Kind k : {kRows, kKeys}) {
        const uint64_t slot = (uint64_t) (stride_ * part_[k].cell), at = (uint64_t) ((const uint8_t*) p - part_[k].base);
        if (!ram_base_ || p < part_[k].base || at >= slot * (uint64_t) slots_) continue;
        const int s = (int) (at / slot);
        const size_t first = (size_t) (at % slot / granule_), n = part_[k].pages[(size_t) s].size();
        size_t end = first + 1;
        while (end < n && in_ram(s, k, end) == in_ram(s, k, first)) ++end;
        return (size_t) (end * granule_ - at % slot);
    }
    return SIZE_MAX;
}

bool Cells::copy(void* to, const void* from, size_t n, void* stream) const {
    for (size_t at = 0; at < n;) {
        uint8_t* const t = (uint8_t*) to + at;
        const uint8_t* const f = (const uint8_t*) from + at;
        const size_t k = std::min({n - at, even(t), even(f)});
        const cudaError_t e = stream ? cudaMemcpyAsync(t, f, k, cudaMemcpyDefault, (cudaStream_t) stream) : cudaMemcpy(t, f, k, cudaMemcpyDefault);
        if (e != cudaSuccess) return cudaGetLastError(), false;
        at += k;
    }
    return true;
}

size_t Cells::count(const Part& p, int64_t positions) const {
    return (size_t) (((uint64_t) (std::min(positions, context_) * p.cell) + granule_ - 1) / granule_);
}

int64_t Cells::backed(int slot) const {
    if (!granule_) return context_;
    int64_t n = context_;
    for (const Part& p : part_) n = std::min(n, (int64_t) (p.pages[(size_t) slot].size() * granule_) / p.cell);
    return n;
}

size_t Cells::granules(int64_t positions) const {
    return granule_ ? count(part_[0], positions) + count(part_[1], positions) : 0;
}

bool Cells::resize(int slot, int64_t positions, vmm::Transfer& pages, std::string& err, size_t ram) {
    if (!granule_) return true;
    for (const Kind k : {kRows, kKeys}) {
        Part& p = part_[k];
        std::vector<unsigned long long>& have = p.pages[(size_t) slot];
        uint8_t* const at = p.base + (size_t) slot * (size_t) (stride_ * p.cell);
        const size_t want = count(p, positions);
        while (have.size() > want) {
            if (in_ram(slot, k, have.size() - 1)) {
                vmm::unmap_at(at + (have.size() - 1) * granule_, granule_);
                drop_ram(slot, k, have.size() - 1);
            } else if (!vmm::unmap(at + (have.size() - 1) * granule_, granule_, have.back(), &pages)) {
                err = "the driver kept a slot's cells";
                return false;
            }
            have.pop_back();
        }
        for (; k == kRows && have.size() < want && ram > 0; --ram) {
            uint8_t* const to = at + have.size() * granule_;
            if (!vmm::map_at(to, granule_, ram_pages_[(size_t) ram_unused_.back()])) {
                err = "backing a slot's cells with RAM failed";
                return false;
            }
            std::vector<int>& in = p.ram[(size_t) slot];
            in.resize(std::max(in.size(), have.size() + 1), -1);
            in[have.size()] = ram_unused_.back();
            ram_unused_.pop_back();
            have.push_back(0);
            if (!vmm::allow(to, granule_, vmm::Place::host)) {
                err = "backing a slot's cells with RAM failed";
                return false;
            }
        }
        while (have.size() < want) {
            const unsigned long long h = vmm::map(at + have.size() * granule_, granule_, nullptr, &pages);
            if (!h) {
                cudaGetLastError();
                err = "no VRAM for a slot's cells";
                return false;
            }
            have.push_back(h);
        }
    }
    return true;
}

}  // namespace qwada::models::mistral5
