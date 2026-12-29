// src/models/qwen4exp/serve/prompt_space.hpp - the prompt buffers that lie in spare VRAM.
//
// One address range for as long as the engine runs, backed only where a read needs it.  The driver can take far longer
// to find a new address range than to back one, so a larger prompt maps the difference and never asks for a range.
#pragma once

#include "qwada/core/vmm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

namespace qwada::models::qwen4exp::serve {

class PromptSpace {
public:
    PromptSpace() = default;
    PromptSpace(const PromptSpace&) = delete;
    PromptSpace& operator=(const PromptSpace&) = delete;
    ~PromptSpace() { close(); }

    /// Reserves the range for up to `most` bytes; without virtual memory management every resize allocates anew.
    void open(uint64_t most) {
        close();
        granule_ = core::vmm::supported() ? core::vmm::granularity() : 0;
        if (granule_ == 0) return;
        range_ = (most + granule_ - 1) / granule_ * granule_;
        base_ = core::vmm::reserve(range_);
        if (base_ == nullptr) range_ = 0;
    }

    /// Backs the first `bytes` bytes; what lies behind them goes back to the driver.  The contents are undefined.
    /// False: out of memory or an error (`status`), and nothing is backed.
    bool resize(uint64_t bytes, cudaError_t& status) {
        status = cudaSuccess;
        if (bytes == bytes_) return true;
        if (bytes_ > 0) status = cudaDeviceSynchronize();
        if (status != cudaSuccess) return false;
        if (plain_ != nullptr || bytes > range_) {
            drop(0);
            if (plain_ != nullptr) status = cudaFree(plain_);
            plain_ = nullptr;
            bytes_ = 0;
            if (bytes == 0 || status != cudaSuccess) return status == cudaSuccess;
            if (bytes > range_) {
                status = cudaMalloc(&plain_, (size_t) bytes);
                if (status != cudaSuccess) { plain_ = nullptr; return false; }
                bytes_ = bytes;
                return true;
            }
        }
        const uint64_t want = (bytes + granule_ - 1) / granule_ * granule_;
        drop(want);
        if (const uint64_t at = mapped(); want > at) {
            bool oom = false;
            const unsigned long long h = core::vmm::map(base_ + at, want - at, &oom);
            if (h == 0) {
                drop(0);
                bytes_ = 0;
                status = oom ? cudaErrorMemoryAllocation : cudaErrorUnknown;
                return false;
            }
            pieces_.push_back({at, want - at, h});
        }
        bytes_ = bytes;
        return true;
    }

    void close() {
        cudaError_t status;
        resize(0, status);
        if (base_ != nullptr) core::vmm::release_range(base_, range_);
        base_ = nullptr;
        range_ = 0;
    }

    void* data() const { return bytes_ == 0 ? nullptr : plain_ != nullptr ? plain_ : base_; }
    uint64_t bytes() const { return bytes_; }

private:
    struct Piece { uint64_t at, bytes; unsigned long long handle; };
    uint64_t mapped() const { return pieces_.empty() ? 0 : pieces_.back().at + pieces_.back().bytes; }
    void drop(uint64_t keep) {
        for (; mapped() > keep; pieces_.pop_back())
            core::vmm::unmap(base_ + pieces_.back().at, pieces_.back().bytes, pieces_.back().handle);
    }

    uint8_t* base_ = nullptr;
    void* plain_ = nullptr;
    uint64_t granule_ = 0, range_ = 0, bytes_ = 0;
    std::vector<Piece> pieces_;
};

// Who holds the space: the read that uses it, or the engine between reads.  Letting go gives the VRAM back.
struct PromptSpaceBack {
    void operator()(PromptSpace* p) const {
        cudaError_t status;
        p->resize(0, status);
    }
};
using HeldPromptSpace = std::unique_ptr<PromptSpace, PromptSpaceBack>;

}  // namespace qwada::models::qwen4exp::serve
