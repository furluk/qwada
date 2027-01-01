// The slots' cells (GPU): random rows keep every byte while their granules change between VRAM and pinned RAM, through copies
// across both, growth and giving back.
#include "models/mistral5/cells.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using qwada::models::mistral5::Cells;
using qwada::core::vmm::Transfer;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("  %-90s %s\n", what, ok ? "PASS" : "FAIL");
    failures += !ok;
}

constexpr int64_t kValue = 5248, kKey = 1296, kContext = 40000, kRows = 12000;
constexpr uint64_t kRam = 48ull << 20;

std::vector<uint8_t> noise(size_t n, unsigned seed) {
    std::mt19937_64 rng(seed);
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i + 8 <= n; i += 8) {
        const uint64_t x = rng();
        std::copy_n(reinterpret_cast<const uint8_t*>(&x), 8, v.data() + i);
    }
    return v;
}
}  // namespace

int main() {
    std::string err;
    Cells c;
    if (!c.open(2, kContext, kValue, kKey, err)) return std::printf("%s\n", err.c_str()), 1;
    if (!c.elastic() || !c.open_ram(kRam, err)) return std::printf("no pinned RAM behind device addresses here: skipped\n"), 77;
    cudaStream_t s = nullptr;
    cudaStreamCreate(&s);
    const auto pages = [&] { return Transfer(c.granule(), kRam); };
    const auto row = [&](int slot) { return c.values() + slot * c.stride() * kValue; };
    const auto size = [&](int slot, int64_t n) { Transfer t = pages(); return c.resize(slot, n, t, err); };
    const auto out = [&](int slot, const std::vector<size_t>& w) { Transfer t = pages(); return c.to_ram(slot, Cells::kRows, w, t, s, err); };
    const auto in = [&](int slot, const std::vector<size_t>& w, size_t kept) { Transfer t = pages(); return c.to_card(slot, Cells::kRows, w, kept, t, s, err); };
    const std::vector<uint8_t> a = noise(kRows * kValue, 1), b = noise(kRows * kValue, 2);
    const auto holds = [&](int slot, const std::vector<uint8_t>& v, size_t n) {
        std::vector<uint8_t> x(n);
        return c.copy(x.data(), row(slot), n, nullptr) && std::equal(x.begin(), x.end(), v.begin());
    };
    const size_t all = a.size(), pool = c.ram_free();

    check(size(0, kRows) && size(1, kRows) && c.backed(0) >= kRows && c.backed(1) >= kRows, "both slots grow");
    check(c.copy(row(0), a.data(), all, nullptr) && c.copy(row(1), b.data(), all, nullptr) && holds(0, a, all) && holds(1, b, all),
          "rows written and read back in VRAM");
    check(out(0, {0, 1, 2, 5, 9}) && c.ram_of(0) == 5 && c.ram_free() == pool - 5 && holds(0, a, all) && holds(1, b, all),
          "some granules in RAM");
    check(c.copy(row(0), b.data(), all, nullptr) && holds(0, b, all) && c.copy(row(0), a.data(), all, nullptr) && holds(0, a, all),
          "rows written into both");
    check(out(1, {3, 4, 5, 6}) && c.copy(row(1), row(0), all, s) && cudaStreamSynchronize(s) == cudaSuccess && holds(1, a, all),
          "one slot copied to the other, each partly in RAM");
    check(size(0, kRows + 6000) && c.ram_of(0) == 5 && holds(0, a, all), "growth beside granules in RAM");
    check(in(0, {1, 5, 9}, c.rows_of(0)) && c.ram_of(0) == 2 && holds(0, a, all), "back to VRAM");
    check(in(0, {0, 2}, 1) && c.ram_of(0) == 0 && holds(0, a, c.granule()), "back to VRAM, only the first one's rows kept");
    check(size(1, 1500) && c.ram_of(1) == 1 && holds(1, a, 1500 * kValue) && c.ram_free() == pool - 1, "a shorter slot gives its RAM back");
    check(size(1, kRows) && c.copy(row(1), b.data(), all, nullptr) && holds(1, b, all), "and grows again");
    const size_t left = c.ram_free();
    const auto born = [&](int slot, int64_t n, size_t ram) { Transfer t = pages(); return c.resize(slot, n, t, err, ram); };
    check(size(0, 1500) && c.ram_of(0) == 0 && born(0, kRows, 7) && c.ram_of(0) == 7 && c.in_ram(0, Cells::kRows, c.rows(1500)) && c.ram_free() == left - 7,
          "growth with its first new rows in RAM");
    check(holds(0, a, 0) && c.copy(row(0), a.data(), all, nullptr) && holds(0, a, all) && holds(1, b, all), "rows written across both");
    std::vector<size_t> ram;
    for (size_t i = 0; i < c.rows_of(0); ++i)
        if (c.in_ram(0, Cells::kRows, i)) ram.push_back(i);
    check(in(0, ram, c.rows_of(0)) && c.ram_of(0) == 0 && holds(0, a, all) && c.ram_free() == left, "back to VRAM");
    check(size(0, 1500) && born(0, kRows, 7) && size(0, 0) && c.ram_free() == left, "given back from RAM");
    // the keys of both slots, across the kinds' border in one pool
    const std::vector<uint8_t> ka = noise(kRows * kKey, 3), kb = noise(kRows * kKey, 4);
    const auto key = [&](int slot) { return c.keys() + slot * c.stride() * kKey; };
    const auto keeps = [&](int slot, const std::vector<uint8_t>& v) {
        std::vector<uint8_t> x(v.size());
        return c.copy(x.data(), key(slot), x.size(), nullptr) && x == v;
    };
    const auto move = [&](int slot, Cells::Kind k, const std::vector<size_t>& w, bool ram) {
        Transfer t = pages();
        return ram ? c.to_ram(slot, k, w, t, s, err) : c.to_card(slot, k, w, SIZE_MAX, t, s, err);
    };
    check(size(0, kRows) && size(1, kRows) && c.copy(row(0), a.data(), all, nullptr) && c.copy(key(0), ka.data(), ka.size(), nullptr) &&
              c.copy(key(1), kb.data(), kb.size(), nullptr) && keeps(0, ka) && keeps(1, kb), "keys written and read back in VRAM");
    std::vector<size_t> every;
    for (size_t i = 0; i < c.keys_of(0); ++i) every.push_back(i);
    check(move(0, Cells::kKeys, every, true) && out(0, {0, 2}) && c.ram_of(0, Cells::kKeys) == every.size() && c.ram_of(0) == every.size() + 2 &&
              c.ram_free() == left - every.size() - 2 && keeps(0, ka) && keeps(1, kb) && holds(0, a, all) && holds(1, b, all), "a slot's keys in RAM");
    check(c.copy(key(1), key(0), ka.size(), s) && cudaStreamSynchronize(s) == cudaSuccess && keeps(1, ka), "keys copied to the other slot from RAM");
    check(size(0, kRows + 6000) && keeps(0, ka) && holds(0, a, all) && c.ram_of(0, Cells::kKeys) == every.size(), "growth beside keys in RAM");
    check(move(0, Cells::kKeys, {every.back()}, false) && keeps(0, ka), "one granule of keys back in VRAM");
    every.pop_back();
    check(move(0, Cells::kKeys, every, false) && c.ram_of(0, Cells::kKeys) == 0 && keeps(0, ka) && holds(0, a, all), "all of them back in VRAM");
    check(size(0, kRows) && move(0, Cells::kKeys, {0, 1}, true) && size(0, 0) && c.ram_free() == left, "keys given back from RAM");
    cudaStreamDestroy(s);
    std::printf("mistral5_cells_test: %d failures\n", failures);
    return failures ? 1 : 0;
}
