// src/models/mistral5/draft_vocab.cpp - see draft_vocab.hpp.
#include "models/mistral5/draft_vocab.hpp"

#include "models/mistral5/model.hpp"
#include "qwada/models/mistral5/kernels.hpp"

#include <algorithm>

namespace qwada::models::mistral5 {

DraftVocab::~DraftVocab() {
    if (read_) cudaEventDestroy(read_);
    if (rows_) cudaFree(rows_);
    if (put_) cudaFreeHost(put_);
}

bool DraftVocab::init(const Mx8& head) {
    head_ = head.w;
    row_bytes_ = head.K / 128 * 132;
    base_ = (int) std::min<int64_t>(head.rows, kBase);
    more_ = base_ < head.rows ? kMore : 0;
    if (more_ == 0) return true;
    place_.assign((size_t) head.rows, -1);
    held_.assign((size_t) more_, -1);
    const size_t bytes = (size_t) more_ * (size_t) row_bytes_, ids = (size_t) more_ * 4;
    if (cudaMalloc((void**) &rows_, bytes + ids) != cudaSuccess || cudaMemset(rows_, 0, bytes) != cudaSuccess ||
        cudaMemset(rows_ + bytes, 0xff, ids) != cudaSuccess ||
        cudaHostAlloc((void**) &put_, 2 * ids, cudaHostAllocMapped) != cudaSuccess ||
        cudaEventCreateWithFlags(&read_, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    ids_ = reinterpret_cast<int32_t*>(rows_ + bytes);
    return true;
}

void DraftVocab::note(const int32_t* tokens, int n) {
    if (more_ == 0) return;
    for (int i = 0; i < n; ++i) {
        const int32_t t = tokens[i];
        if (t < base_ || t >= (int32_t) place_.size() || place_[(size_t) t] >= 0) continue;
        int32_t& h = held_[(size_t) next_];
        if (h >= 0) place_[(size_t) h] = -1;
        h = t;
        place_[(size_t) t] = next_;
        fresh_.push_back(next_);
        next_ = (next_ + 1) % more_;
    }
}

void DraftVocab::bring(cudaStream_t stream) {
    if (fresh_.empty()) return;
    std::sort(fresh_.begin(), fresh_.end());
    fresh_.erase(std::unique(fresh_.begin(), fresh_.end()), fresh_.end());
    const int n = (int) fresh_.size();
    cudaEventSynchronize(read_);
    for (int i = 0; i < n; ++i) put_[i] = held_[(size_t) fresh_[(size_t) i]], put_[more_ + i] = fresh_[(size_t) i];
    head_rows(head_, row_bytes_, put_, put_ + more_, n, rows_, ids_, stream);
    cudaEventRecord(read_, stream);
    fresh_.clear();
}

}  // namespace qwada::models::mistral5
