// src/models/mistral5/window_cells.cpp - the VRAM behind the slots' cells: it comes from the experts' copies as the
// conversations grow, and goes back to them beside the windows once another conversation has the slot.
#include "models/mistral5/window.hpp"

#include "qwada/log.hpp"

#include <algorithm>

namespace qwada::models::mistral5 {

namespace {
constexpr const char* kArea = "qwada mistral5";
constexpr int64_t kStep = 4096;    // positions the cells grow by, and what every slot keeps
constexpr int64_t kBack = 8192;    // positions given back beside a window
constexpr int64_t kSlack = kMaxDrafts + 1;   // the drafts' cells lie past the window's

int64_t stepped(int64_t positions) { return (std::max<int64_t>(positions, 1) + kSlack + kStep - 1) / kStep * kStep; }
}  // namespace

bool Windows::hold(int slot, int64_t positions, std::string& err) {
    want_[(size_t) slot] = positions;
    const int64_t had = cells_.backed(slot), copies = m_.experts().slots();
    if (!reach(slot, positions, err)) return false;
    if (cells_.backed(slot) > had && copies > 0)
        log::info(kArea, "slot %d: VRAM for %lld positions, %lld -> %lld experts' copies", slot, (long long) cells_.backed(slot),
                  (long long) copies, (long long) m_.experts().slots());
    return true;
}

bool Windows::reach(int slot, int64_t positions, std::string& err) {
    want_[(size_t) slot] = std::max(want_[(size_t) slot], positions);
    return std::min(positions + kSlack, m_.context()) <= cells_.backed(slot) || move_cells(slot, stepped(positions), err);
}

bool Windows::ahead(int reader, int64_t rows, std::string& err) {
    for (int s = 0; s < slots_; ++s)
        if (s != reader && lately(s) && !reach(s, std::min(end_[(size_t) s] + rows, m_.context()), err)) return false;
    return true;
}

bool Windows::beside(int reader) const {
    for (int s = 0; s < slots_; ++s)
        if (s != reader && lately(s) && std::min(end_[(size_t) s] + kRows + kSlack, m_.context()) > cells_.backed(s)) return false;
    return true;
}

// The slot's first `positions` backed and no more: the granules change sides with the experts' copies.
bool Windows::move_cells(int slot, int64_t positions, std::string& err) {
    Experts& ex = m_.experts();
    if (prompt_ && !prompt_->end(err)) return false;
    if (prompt_ && prompt_->open()) {
        err = "a prompt read holds the VRAM a slot's cells need";
        return false;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the stream failed";
        return false;
    }
    const uint64_t had = cells_.held(slot), need = cells_.bytes(positions);
    core::vmm::Transfer pages(cells_.granule(), std::max(had, need));
    if (need > had && !ex.give_up(need - had, prompt_ ? prompt_->least_slots() : 0, pages, err)) return false;
    std::string back;
    const bool ok = cells_.resize(slot, positions, pages, err);
    if (ex.take_back(pages, back)) return ok;
    if (ok) err = back;
    return false;
}

// Some of what the slots hold past their conversations, unless a read has the copies.
bool Windows::give_back(std::string& err) {
    if (!cells_.elastic() || prompt_->open()) return true;
    for (int s = 0; s < slots_; ++s) {
        const int64_t most = stepped(want_[(size_t) s]);
        if (cells_.held(s) > cells_.bytes(most)) return move_cells(s, std::max(most, cells_.backed(s) - kBack), err);
    }
    return true;
}

}  // namespace qwada::models::mistral5
