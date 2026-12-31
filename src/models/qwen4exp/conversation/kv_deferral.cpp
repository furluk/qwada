#include "qwada/core/host_plan.hpp"
#include "qwada/models/qwen4exp/decode/conversation_snapshot.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>

namespace qwada::core {

namespace {
constexpr size_t kAll = std::numeric_limits<size_t>::max();
}

ConversationKvDeferral::~ConversationKvDeferral() {
    if (worker_.joinable()) worker_.join();
    for (void* e : events_)
        if (e) cudaEventDestroy(static_cast<cudaEvent_t>(e));
    if (stream_) cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
    if (pinned_) cudaFreeHost(pinned_);
}

bool ConversationKvDeferral::reserve(std::string& error) {
    if (ready_) return true;
    cudaStream_t s = nullptr;
    bool ok = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess;
    stream_ = s;
    for (void*& e : events_) {
        cudaEvent_t ev = nullptr;
        ok = ok && cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
        e = ev;
    }
    ok = ok && host_alloc(&pinned_, 2 * kHalfBytes, cudaHostAllocDefault) == cudaSuccess;
    if (!ok) {
        cudaGetLastError();
        error = "cannot allocate the deferred K/V copy's stream and buffer";
        return false;
    }
    ready_ = true;
    return true;
}

void ConversationKvDeferral::start(std::vector<ConversationKvPiece> pieces, const SessionState& session,
                                   const void* image, int64_t first) {
    pieces_ = std::move(pieces);
    std::stable_sort(pieces_.begin(), pieces_.end(), [first](const ConversationKvPiece& a, const ConversationKvPiece& b) {
        const bool a_later = a.cell + kBlockCells <= first, b_later = b.cell + kBlockCells <= first;
        return a_later != b_later ? b_later : a.cell < b.cell;
    });
    owner_ = session.qsa_states;
    image_ = image;
    status_ = cudaSuccess;
    left_.store(pieces_.empty() ? kAll : 0);
    int dev = 0;
    cudaGetDevice(&dev);
    worker_ = std::thread([this, dev] { copy(dev); });
}

void ConversationKvDeferral::copy(int dev) {
    auto stream = static_cast<cudaStream_t>(stream_);
    int st = cudaSetDevice(dev);
    struct Half { size_t first = 0, last = 0; };
    std::array<Half, 2> half;
    size_t next = 0;
    auto at = [&](int h) { return static_cast<uint8_t*>(pinned_) + (size_t) h * kHalfBytes; };
    auto issue = [&](int h) {
        half[(size_t) h] = {next, next};
        for (size_t used = 0; st == cudaSuccess && next < pieces_.size() && used + pieces_[next].bytes <= kHalfBytes; ++next) {
            const ConversationKvPiece& p = pieces_[next];
            if (p.in_ram) std::memcpy(p.dst, p.src, p.bytes);   // a streamed layer's cells go straight to the image
            else st = cudaMemcpyAsync(at(h) + used, p.src, p.bytes, cudaMemcpyDeviceToHost, stream);
            used += p.bytes;
        }
        half[(size_t) h].last = next;
        if (st == cudaSuccess) st = cudaEventRecord(static_cast<cudaEvent_t>(events_[(size_t) h]), stream);
    };
    // one half is in transfer while the other's bytes go to the image
    issue(0);
    for (int h = 0; st == cudaSuccess && half[(size_t) h].first < half[(size_t) h].last; h ^= 1) {
        issue(h ^ 1);
        if (st == cudaSuccess) st = cudaEventSynchronize(static_cast<cudaEvent_t>(events_[(size_t) h]));
        if (st != cudaSuccess) break;
        const Half& done = half[(size_t) h];
        left_.store(done.last < pieces_.size() ? done.last : kAll, std::memory_order_release);
        left_.notify_all();
        const uint8_t* from = at(h);
        for (size_t i = done.first; i < done.last; from += pieces_[i].bytes, ++i)
            if (!pieces_[i].in_ram) std::memcpy(pieces_[i].dst, from, pieces_[i].bytes);
    }
    if (st != cudaSuccess) (void) cudaStreamSynchronize(stream);
    status_ = st;
    left_.store(kAll, std::memory_order_release);
    left_.notify_all();
}

void ConversationKvDeferral::wait(int64_t from, int64_t to, bool slots) {
    size_t v = left_.load(std::memory_order_acquire), need = pieces_.size();
    for (; need > v; --need) {   // up to the last piece that is asked for
        const ConversationKvPiece& p = pieces_[need - 1];
        if ((slots && p.in_slots) || (p.cell < to && p.cell + kBlockCells > from)) break;
    }
    for (; v < need; v = left_.load(std::memory_order_acquire)) left_.wait(v, std::memory_order_acquire);
}

bool ConversationKvDeferral::copied() const { return image_ == nullptr || left_.load(std::memory_order_acquire) == kAll; }

bool ConversationKvDeferral::finish(std::string& error) {
    if (worker_.joinable()) worker_.join();
    image_ = owner_ = nullptr;
    pieces_.clear();
    if (status_ == cudaSuccess) return true;
    error = std::string("conversation K/V deferred copy: ") + cudaGetErrorString((cudaError_t) status_);
    status_ = cudaSuccess;
    return false;
}

} // namespace qwada::core
