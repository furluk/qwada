// src/models/mistral5/cells.cpp - see cells.hpp.
#include "models/mistral5/cells.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace qwada::models::mistral5 {
namespace vmm = core::vmm;

namespace {
constexpr int64_t kCellAlign = 16;   // a cell's bytes are a multiple of it
}

Cells::~Cells() {
    for (Part& p : part_) {
        if (!p.base) continue;
        if (!granule_) {
            cudaFree(p.base);
            continue;
        }
        const uint64_t slot = (uint64_t) (stride_ * p.cell);
        for (size_t s = 0; s < p.pages.size(); ++s)
            for (size_t i = 0; i < p.pages[s].size(); ++i) vmm::unmap(p.base + s * slot + i * granule_, granule_, p.pages[s][i]);
        vmm::release_range(p.base, slot * (uint64_t) slots_);
    }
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
        p.pages.resize((size_t) slots);
        if (granule_) p.base = vmm::reserve(all);
        else if (cudaMalloc((void**) &p.base, all) != cudaSuccess) cudaGetLastError(), p.base = nullptr;
        if (p.base) continue;
        err = "--max-context " + std::to_string(context) + " needs " + std::to_string(all >> 20) + " MiB of " +
              (granule_ ? "address space" : "VRAM") + " for the slots' caches";
        return false;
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

uint64_t Cells::bytes(int64_t positions) const {
    return granule_ ? (count(part_[0], positions) + count(part_[1], positions)) * granule_ : 0;
}

uint64_t Cells::held(int slot) const {
    return (part_[0].pages[(size_t) slot].size() + part_[1].pages[(size_t) slot].size()) * granule_;
}

bool Cells::resize(int slot, int64_t positions, vmm::Transfer& pages, std::string& err) {
    if (!granule_) return true;
    for (Part& p : part_) {
        std::vector<unsigned long long>& have = p.pages[(size_t) slot];
        uint8_t* const at = p.base + (size_t) slot * (size_t) (stride_ * p.cell);
        const size_t want = count(p, positions);
        while (have.size() > want) {
            if (!vmm::unmap(at + (have.size() - 1) * granule_, granule_, have.back(), &pages)) {
                err = "the driver kept a slot's cells";
                return false;
            }
            have.pop_back();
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
