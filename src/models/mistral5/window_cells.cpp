// src/models/mistral5/window_cells.cpp - the memory behind the slots' cells. Their VRAM comes from the experts' copies as the
// conversations grow, and goes back to them beside the windows once another conversation has the slot. With pinned RAM for them,
// the rows a window seldom picks lie there: those far behind a conversation's end, and all of an idle one's. An idle one's keys
// follow them when a long read needs the VRAM, and come back with its next tokens.
#include "models/mistral5/window.hpp"

#include "qwada/log.hpp"

#include <algorithm>
#include <chrono>

namespace qwada::models::mistral5 {

namespace {
constexpr const char* kArea = "qwada mistral5";
constexpr int64_t kStep = 4096;    // positions the cells grow by, and what every slot keeps
constexpr int64_t kBack = 8192;    // positions given back beside a window
constexpr size_t kMove = 8;        // granules that change sides beside a window
constexpr int64_t kIdle = 1024;    // windows without a slot until its conversation counts as idle
constexpr int64_t kIdleLeast = 16384;   // positions from which an idle one's rows are worth moving
constexpr int64_t kReadBack = 8;     // rows of a read for each granule in RAM from which all of them are worth bringing back
constexpr int64_t kSlack = kMaxDrafts + 1;   // the drafts' cells lie past the window's

// a prompt's first window always fits too: it may run beside another's read
int64_t stepped(int64_t positions) { return (std::max<int64_t>(positions, 1) + kRows + kSlack + kStep - 1) / kStep * kStep; }
}  // namespace

bool Windows::hold(int slot, int64_t positions, std::string& err) {
    want_[(size_t) slot] = positions;
    const int64_t had = cells_.backed(slot), copies = m_.experts().slots() / Experts::kParts;
    if (!reach(slot, positions, err) || !keys_in(slot, err)) return false;
    used_[(size_t) slot] = serial_;
    if (cells_.backed(slot) > had && copies > 0)
        log::info(kArea, "slot %d: VRAM for %lld positions, %lld -> %lld experts' copies", slot, (long long) cells_.backed(slot),
                  (long long) copies, (long long) m_.experts().slots() / Experts::kParts);
    return true;
}

bool Windows::room(int slot, int64_t positions, bool& ok, std::string& err) {
    ok = std::min(positions + kSlack, m_.context()) <= cells_.backed(slot);
    if (ok) return want_[(size_t) slot] = std::max(want_[(size_t) slot], positions), true;
    if (prompt_ && !prompt_->end(err)) return false;
    if (still()) return true;
    const int64_t to = stepped(positions);
    const auto lacks = [&] { return cells_.granules(to) - cells_.granules_of(slot); };
    if (lacks() > spare() && !make_room(lacks(), err)) return false;
    const size_t need = lacks(), have = spare(), ram = need > have ? need - have : 0;
    // new keys start in VRAM, and there is always room there for every slot's
    ok = ram <= ram_free() && need + owed() <= have + cells_.rows(to) - std::min(cells_.rows(to), cells_.rows_of(slot));
    if (!ok) return true;
    want_[(size_t) slot] = std::max(want_[(size_t) slot], positions);
    return move_cells(slot, to, err, ram);
}

bool Windows::reach(int slot, int64_t positions, std::string& err) {
    bool ok = false;
    if (!room(slot, positions, ok, err)) return false;
    if (!ok) err = "no memory for " + std::to_string(positions) + " positions";
    return ok;
}

bool Windows::release(int slot, std::string& err) {
    want_[(size_t) slot] = end_[(size_t) slot] = 0;
    seen_[(size_t) slot] = 0;
    return !cells_.elastic() || cells_.granules_of(slot) <= cells_.granules(stepped(0)) || move_cells(slot, stepped(0), err);
}

bool Windows::ahead(int reader, int64_t rows, std::string& err) {
    bool ok = true;
    for (int s = 0; s < slots_; ++s)
        if (s != reader && lately(s) && !room(s, std::min(end_[(size_t) s] + rows, m_.context()), ok, err)) return false;
    return true;
}

bool Windows::beside(int reader) const {
    for (int s = 0; s < slots_; ++s)
        if (s != reader && lately(s) && std::min(end_[(size_t) s] + kRows + kSlack, m_.context()) > cells_.backed(s)) return false;
    return true;
}

// What the copies can give, in granules.
size_t Windows::spare() const {
    return cells_.elastic() ? (size_t) (m_.experts().spare(prompt_ ? prompt_->least_slots() : 0) / cells_.granule()) : 0;
}

// `f` with `takes` bytes of the copies' VRAM in its argument; what it leaves there, at most `gives` more, goes back to them.
bool Windows::change(uint64_t takes, uint64_t gives, const std::function<bool(core::vmm::Transfer&)>& f, std::string& err) {
    Experts& ex = m_.experts();
    if (prompt_ && !prompt_->end(err)) return false;
    if (still()) {
        err = "a read holds the VRAM a slot's cells need";
        return false;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the stream failed";
        return false;
    }
    core::vmm::Transfer pages(cells_.granule(), std::max(takes, gives));
    if (takes > 0 && !ex.give_up(takes, prompt_ ? prompt_->least_slots() : 0, pages, err)) return false;
    std::string back;
    const bool ok = f(pages);
    if (ex.take_back(pages, back)) return ok;
    if (ok) err = back;
    return false;
}

bool Windows::set_low(bool low, std::string& err) {
    if (prompt_ && !prompt_->end(err)) return false;
    if (still()) {
        err = "a read holds the experts' VRAM";
        return false;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the stream failed";
        return false;
    }
    return m_.experts().set_low(low, prompt_ ? prompt_->least_slots() : 0, err);
}

// The slot's first `positions` backed and no more, the first `ram` new granules of rows in RAM.
bool Windows::move_cells(int slot, int64_t positions, std::string& err, size_t ram) {
    const size_t had = cells_.granules_of(slot) + ram, need = cells_.granules(positions);
    return change(need > had ? (need - had) * cells_.granule() : 0, cells_.on_card(slot) * cells_.granule(),
                  [&](core::vmm::Transfer& pages) { return cells_.resize(slot, positions, pages, err, ram); }, err);
}

bool Windows::cells_out(int slot, Cells::Kind k, const std::vector<size_t>& which, std::string& err) {
    return which.empty() || change(0, which.size() * cells_.granule(), [&](core::vmm::Transfer& pages) {
        return cells_.to_ram(slot, k, which, pages, stream_, err);
    }, err);
}

bool Windows::cells_in(int slot, Cells::Kind k, const std::vector<size_t>& which, size_t kept, std::string& err) {
    return which.empty() || change(which.size() * cells_.granule(), 0, [&](core::vmm::Transfer& pages) {
        return cells_.to_card(slot, k, which, kept, pages, stream_, err);
    }, err);
}

// The slot's first granules of a kind, before number `end`, that can go to RAM: at most `most`.
std::vector<size_t> Windows::on_card(int slot, Cells::Kind k, size_t end, size_t most) const {
    std::vector<size_t> out;
    most = std::min(most, ram_free());
    for (size_t i = 0; i < end && out.size() < most; ++i)
        if (!cells_.in_ram(slot, k, i)) out.push_back(i);
    return out;
}

// The pinned RAM the slots' cells may take; the rest is for keys and rows that change places.
size_t Windows::ram_free() const { return cells_.ram_free() - std::min(cells_.ram_free(), swap_); }

// The granules of keys in RAM that rows of any slot cannot make room for in VRAM.
size_t Windows::owed() const {
    size_t keys = 0, rows = 0;
    for (int s = 0; s < slots_; ++s) keys += cells_.ram_of(s, Cells::kKeys), rows += cells_.rows_of(s) - cells_.ram_of(s, Cells::kRows);
    return keys - std::min(keys, rows);
}

// The slot's keys come back to VRAM, rows of any slot making room for them.
bool Windows::keys_in(int slot, std::string& err) {
    while (cells_.ram_of(slot, Cells::kKeys) > 0) {
        if (prompt_ && !prompt_->end(err)) return false;
        if (still()) return true;
        swap_ = 0;
        const size_t n = cells_.ram_of(slot, Cells::kKeys);
        const bool made = n <= spare() || make_room(n, err);
        swap_ = kSwap;
        if (!made) return false;
        std::vector<size_t> in;
        for (size_t i = 0, most = spare(); i < cells_.keys_of(slot) && in.size() < most; ++i)   // making room may have trimmed them
            if (cells_.in_ram(slot, Cells::kKeys, i)) in.push_back(i);
        if (in.empty()) return true;
        if (!cells_in(slot, Cells::kKeys, in, cells_.keys_of(slot), err)) return false;
    }
    return true;
}

// The slot's granules of rows whose place is in RAM: its first ones, this many.
size_t Windows::to_ram_before(int slot) const {
    if (!cells_.has_ram()) return 0;
    const size_t all = cells_.rows_of(slot);
    if ((int64_t) (serial_ - used_[(size_t) slot]) > kIdle) return want_[(size_t) slot] < kIdleLeast ? 0 : all;
    return std::min(all, cells_.whole_before(std::max<int64_t>(want_[(size_t) slot] - resident_, 0)));
}

// The slot's granules of rows that its conversation reaches, and those of them in RAM.
size_t Windows::rows_within(int slot) const {
    return std::min(cells_.rows_of(slot), cells_.any_before(stepped(want_[(size_t) slot])));
}

size_t Windows::ram_within(int slot) const {
    size_t n = 0;
    for (size_t i = rows_within(slot); i-- > 0;) n += cells_.in_ram(slot, Cells::kRows, i);
    return n;
}

// What the slot holds past its conversation goes back.
bool Windows::trim(int slot, std::string& err) {
    const int64_t most = stepped(want_[(size_t) slot]);
    return cells_.granules_of(slot) <= cells_.granules(most) || move_cells(slot, most, err);
}

// Tries to leave the copies `need` granules to give: what the slots hold past their conversations, then the rows whose place is
// in RAM, then the oldest rows of any slot.
bool Windows::make_room(size_t need, std::string& err) {
    for (int s = 0; s < slots_; ++s)
        if (!trim(s, err)) return false;
    for (const bool any : {false, true})
        for (int s = 0; s < slots_; ++s) {
            const size_t end = any ? cells_.rows_of(s) : to_ram_before(s), have = spare();
            if (have >= need || ram_free() == 0) return true;
            if (!cells_out(s, Cells::kRows, on_card(s, Cells::kRows, end, need - have + 1), err)) return false;
        }
    return true;
}

bool Windows::make_way(const std::vector<int>& readers, int64_t rows, int64_t all, int64_t last, const std::vector<int>& busy, std::string& err) {
    if (!cells_.elastic() || prompt_->serves(rows, last)) return true;
    if (!prompt_->end(err)) return false;
    Experts& ex = m_.experts();
    const auto among = [](const std::vector<int>& v, int s) { return std::find(v.begin(), v.end(), s) != v.end(); };
    const uint64_t granule = cells_.granule(), slot = (uint64_t) ex.slot_bytes();
    uint64_t own = 0;
    for (const int s : readers) own += ram_within(s) * granule;
    const int64_t before = ex.slots(), want = prompt_->most_slots(rows, last) + (int64_t) ((own + slot - 1) / slot);
    // conversations that ended leave VRAM behind, and theirs needs no copy: a read holds up what gives it back beside the windows
    const auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < slots_ && ex.slots() < want; ++s)
        if (!trim(s, err)) return false;
    const int64_t had = ex.slots();
    if (had > before)
        log::info(kArea, "K/V: unused cells back before a read, %lld -> %lld experts' copies, %.0f ms", (long long) before / Experts::kParts,
                  (long long) had / Experts::kParts, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    if (!cells_.has_ram()) return true;
    enum Step { placed, any, keys };
    for (const Step step : {placed, any, keys}) {
        if (step == keys && all <= PromptPath::kPassRows) break;
        for (int s = 0; s < slots_ && ex.slots() < want; ++s) {
            if (among(readers, s) || (step != placed && among(busy, s)) || (step == keys && want_[(size_t) s] < kIdleLeast)) continue;
            const size_t need = (size_t) (((uint64_t) (want - ex.slots()) * slot + granule - 1) / granule);
            if (all < kReadBack * (int64_t) need) return true;
            const Cells::Kind k = step == keys ? Cells::kKeys : Cells::kRows;
            const size_t end = step == placed ? to_ram_before(s) : step == any ? cells_.rows_of(s) : cells_.keys_of(s);
            if (!cells_out(s, k, on_card(s, k, end, need), err)) return false;
        }
    }
    if (ex.slots() > had)
        log::info(kArea, "K/V: cells to RAM before a read, %lld -> %lld experts' copies", (long long) had / Experts::kParts,
                  (long long) ex.slots() / Experts::kParts);
    return true;
}

bool Windows::bring(int slot, int64_t pos, int64_t rows, std::string& err) {
    if (!cells_.has_ram()) return true;
    const size_t ram = ram_within(slot), first = rows >= kReadBack * (int64_t) ram ? 0 : to_ram_before(slot), most = std::min(spare(), ram);
    std::vector<size_t> in;
    for (size_t i = rows_within(slot); i-- > first && in.size() < most;)
        if (cells_.in_ram(slot, Cells::kRows, i)) in.push_back(i);
    return cells_in(slot, Cells::kRows, in, cells_.any_before(pos), err);
}

// Beside a window: some of what the slots hold past their conversations goes back, or some rows go where their place is.
bool Windows::tidy(std::string& err) {
    if (!cells_.elastic() || still()) return true;
    for (int s = 0; s < slots_; ++s) {
        const int64_t most = stepped(want_[(size_t) s]);
        if (cells_.granules_of(s) > cells_.granules(most)) return move_cells(s, std::max(most, cells_.backed(s) - kBack), err);
    }
    if (!cells_.has_ram()) return true;
    for (int s = 0; s < slots_; ++s) {
        const size_t ram = to_ram_before(s), all = cells_.rows_of(s);
        const std::vector<size_t> out = on_card(s, Cells::kRows, ram, kMove);
        std::vector<size_t> in;
        // one in use moves on by a granule every few windows: they go together
        if (!out.empty() && (out.size() == kMove || ram == all)) return cells_out(s, Cells::kRows, out, err);
        if (cells_.ram_of(s, Cells::kRows) == 0) continue;
        for (size_t i = all; i-- > ram && in.size() < kMove;)
            if (cells_.in_ram(s, Cells::kRows, i)) in.push_back(i);
        if (!in.empty() && spare() >= in.size()) return cells_in(s, Cells::kRows, in, all, err);
    }
    return true;
}

}  // namespace qwada::models::mistral5
