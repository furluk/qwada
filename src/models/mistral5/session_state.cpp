// src/models/mistral5/session_state.cpp - a conversation's running state and cells for checkpoints and parking (adapted from
// Basalt).
#include "models/mistral5/session.hpp"
#include "qwada/core/landed_copy.hpp"

#include "qwada/core/conversation_cache.hpp"

#include <algorithm>

namespace qwada::models::mistral5 {

namespace {
constexpr int kCellFormat = 0x4d36;   // the cells' two ranges as they lie
}

model::Result Session::set_low_memory(bool low, int64_t& expert_slots) {
    std::string err;
    if (!win_.set_low(low, err)) return fail(err);
    expert_slots = m_.experts().slots() / Experts::kParts;
    return {};
}

// The DeltaProduct layers' kept states and convolution histories, and the last row's final state for the MTP block.
size_t Session::running_bytes() const { return (win_.gs_floats() + win_.gconv_floats() + (m_.mtp() ? (size_t) g_.n_embd : 0)) * 4; }

model::Result Session::save_running(uint8_t* host, int64_t pos) {
    std::string err;
    if (st_.stale || pos < 0) return fail("the conversation has no state to save");
    if (!settle(pos, err)) return fail(err);
    if (cudaStreamSynchronize(win_.stream()) != cudaSuccess) return fail("the session stream failed");
    const std::pair<const float*, size_t> parts[] = {{win_.gs(st_.id), win_.gs_floats()}, {win_.gconv(st_.id), win_.gconv_floats()}, {win_.tap(st_.id), m_.mtp() ? (size_t) g_.n_embd : 0}};
    for (const auto& [p, n] : parts) {
        if (n > 0 && cudaMemcpy(host, p, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return fail("saving the state failed");
        host += n * 4;
    }
    return {};
}

model::Result Session::restore_running(const uint8_t* host, int64_t pos) {
    if (pos < 0 || pos > m_.context()) return fail("a restored position outside the context");
    if (cudaStreamSynchronize(win_.stream()) != cudaSuccess) return fail("the session stream failed");
    const std::pair<float*, size_t> parts[] = {{win_.gs(st_.id), win_.gs_floats()}, {win_.gconv(st_.id), win_.gconv_floats()}, {win_.tap(st_.id), m_.mtp() ? (size_t) g_.n_embd : 0}};
    for (const auto& [p, n] : parts) {
        if (n > 0 && core::landed_copy(p, host, n * 4) != cudaSuccess) return fail("restoring the state failed");
        host += n * 4;
    }
    take_state(pos);
    return {};
}

// The slot's kept states are those before position `pos`.
void Session::take_state(int64_t pos) {
    st_.win_pos = pos;
    st_.win_rows = 0;
    st_.mtp_next = m_.mtp() && pos > 0 ? pos - 1 : 0;
    st_.stale = false;
    head_rows_ = 0;
    pending_ = 0;
}

model::Result Session::copy_conversation(model::ModelSession& from, int64_t positions, const uint8_t* running) {
    auto& src = static_cast<Session&>(from);
    std::string err;
    if (positions < 1 || positions > m_.context() || &src == this) return fail("no conversation to copy");
    if (!running && src.st_.stale) return fail("the conversation has no state to copy");
    if (!running && !src.settle(positions, err)) return fail(err);
    st_.stale = true;   // until all of it is in
    if (!win_.hold(st_.id, positions, err)) return fail(err);
    const auto to = cell_ranges(), cells = src.cell_ranges();
    for (size_t i = 0; i < to.size(); ++i)
        if (!win_.copy_cells(to[i].first, cells[i].first, (size_t) (positions * to[i].second), win_.stream())) return fail("copying the cells failed");
    if (running) return restore_running(running, positions);
    cudaMemcpyAsync(win_.gs(st_.id), win_.gs(src.st_.id), win_.gs_floats() * 4, cudaMemcpyDeviceToDevice, win_.stream());
    cudaMemcpyAsync(win_.gconv(st_.id), win_.gconv(src.st_.id), win_.gconv_floats() * 4, cudaMemcpyDeviceToDevice, win_.stream());
    cudaMemcpyAsync(win_.tap(st_.id), win_.tap(src.st_.id), (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, win_.stream());
    if (cudaStreamSynchronize(win_.stream()) != cudaSuccess) return fail("copying the conversation failed");
    take_state(positions);
    return {};
}

model::Result Session::reserve(int64_t positions) {
    std::string err;
    bool ok = false;
    if (!win_.room(st_.id, std::min(positions, m_.context()), ok, err)) return fail(err);
    return ok ? model::Result{} : model::Result{model::Status::NoRoom, "no memory for a conversation of " + std::to_string(positions) + " tokens (--kv-ram-mib)"};
}

model::Result Session::release() {
    std::string err;
    st_.stale = true;
    return win_.release(st_.id, err) ? model::Result{} : fail(err);
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return fail("positions past the context");
    if (cudaStreamSynchronize(win_.stream()) != cudaSuccess) return fail("the session stream failed");
    kv.clear();
    for (const auto& [from, cell] : cell_ranges()) {
        core::ConversationKv k;
        k.format = kCellFormat;
        k.page_size = 1;
        k.cells = positions;
        k.head_dim = cell;
        k.k.resize_for_overwrite((size_t) (positions * cell));
        if (!k.k.visit(0, k.k.size(), [&](uint8_t* p, size_t n, size_t at) {
                return win_.copy_cells(p, from + at, n);
            }))
            return fail("reading the cells back failed");
        kv.push_back(std::move(k));
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return fail("positions past the context");
    const auto ranges = cell_ranges();
    bool same = kv.size() == ranges.size();
    for (size_t i = 0; same && i < kv.size(); ++i)
        same = kv[i].format == kCellFormat && kv[i].cells >= positions && kv[i].head_dim == ranges[i].second &&
               kv[i].k.size() >= (size_t) (positions * ranges[i].second);
    if (!same) return fail("a parked conversation has other cells");
    std::string err;
    if (!win_.hold(st_.id, positions, err)) return fail(err);
    if (cudaStreamSynchronize(win_.stream()) != cudaSuccess) return fail("the session stream failed");
    for (size_t i = 0; i < kv.size(); ++i)
        if (!kv[i].k.visit(0, (size_t) (positions * ranges[i].second), [&](const uint8_t* p, size_t n, size_t at) {
                return win_.copy_cells(ranges[i].first + at, p, n);
            }))
            return fail("writing the cells back failed");
    st_.stale = true;   // until restore_running
    return {};
}

}  // namespace qwada::models::mistral5
