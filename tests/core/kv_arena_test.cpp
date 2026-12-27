// The elastic KV pools (kv_arena.hpp).  Mapping backs whole pages of every array, zeroed; unmapping gives the VRAM
// back and keeps the cells below the cut exactly as they were; the addresses never move.  Needs a CUDA device with
// virtual memory management (exits 77 without one).
#include "../exclusive_cuda.hpp"
#include "../../src/models/qwen4exp/decode/dmtp_context.hpp"
#include "qwada/core/ram_pool.hpp"
#include "qwada/models/qwen4exp/decode/kv_arena.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {
int fail(const char* what, const std::string& err = "") {
    std::fprintf(stderr, "FAIL %s %s\n", what, err.c_str());
    return 1;
}

size_t free_vram() {
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    return f;
}

// every byte of the first `bytes` of `p` equals `v`
bool all(const uint8_t* p, uint64_t bytes, uint8_t v) {
    std::vector<uint8_t> h((size_t) bytes);
    if (cudaMemcpy(h.data(), p, (size_t) bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    for (const uint8_t x : h)
        if (x != v) return false;
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--exclusive-cuda" && !qwada::test::claim_cuda()) return 1;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    // INT8 geometry of one QSA layer: per page of 64 cells, 4 KV heads x 128 codes (K, V) and 2 scales each (K, V)
    constexpr int64_t kPage = 64, kPages = 4096;
    const std::vector<uint64_t> page_bytes = {kPage * 4 * 128, kPage * 4 * 128, kPage * 4 * 2 * 2, kPage * 4 * 2 * 2};
    qwada::core::KvArena a;
    std::string err;
    if (!a.open(page_bytes, kPages, kPage, err)) {
        if (err.find("virtual memory management") != std::string::npos) {
            std::printf("%s: skipped\n", err.c_str());
            return 77;
        }
        return fail("open", err);
    }
    if (a.cells() != 0 || a.mapped_bytes() != 0 || a.max_cells() != kPages * kPage) return fail("open sizes");
    {
        using namespace qwada::core::dflash2;
        DmtpContext short_target, short_draft, d;
        if (!short_target.open(W, 262144, err) || short_target.limit != W || short_target.arena.valid())
            return fail("DMTP short target", err);
        if (!short_draft.open(1048576, 192, err) || !short_draft.fits(192 - B) || short_draft.fits(193 - B))
            return fail("DMTP short checkpoint boundary", err);
        if (!d.open(1048576, 262144, err) || !d.fits(262144 - B) || d.fits(262145 - B) || d.fits(1048576))
            return fail("DMTP full block boundary", err);
        const auto bytes = d.arena.mapped_bytes();
        auto* const k = d.arena.array(0);
        const size_t keep = (size_t) d.initial * dmtp_kv * sizeof(uint16_t);
        if (d.cap >= d.limit || cudaMemset(k, 0x5a, keep) != cudaSuccess ||
            cudaMemset(d.arena.array(2), 0, feature_bytes) != cudaSuccess)
            return fail("DMTP initial backing");
        d.budget = bytes;
        if (d.resize(d.initial + 1, err) || d.arena.mapped_bytes() != bytes || !all(k, keep, 0x5a))
            return fail("DMTP grew without a grant");
        err.clear();
        d.budget = d.backing(d.initial + 1);
        if (!d.resize(d.initial + 1, err) || d.cap <= d.initial || d.arena.mapped_bytes() != d.budget || d.budget <= bytes ||
            d.arena.array(0) != k || !all(k, keep, 0x5a)) return fail("DMTP grow", err);
        const size_t scratch = attention_workspace(dmtp_dim, d.cap) * sizeof(float);
        if (cudaMemset(d.arena.array(2), 0, scratch) != cudaSuccess ||
            cudaMemset(d.arena.array(1), 0, (size_t) d.cap * dmtp_kv * sizeof(uint16_t)) != cudaSuccess ||
            !d.resize(0, err) || d.cap != d.initial || d.arena.mapped_bytes() != bytes || !all(k, keep, 0x5a))
            return fail("DMTP scratch and shrink", err);
    }
    std::vector<uint8_t*> base;
    for (size_t i = 0; i < page_bytes.size(); ++i) base.push_back(a.array(i));
    // back 10000 cells: whole pages, and whole granules of each array
    if (!a.map(10000, err)) return fail("map", err);
    if (a.cells() < 10000 || a.cells() % kPage != 0) return fail("map cells");
    if (a.grow_bytes(10000) != 0 || a.mapped_bytes() != a.bytes_for(10000)) return fail("map bytes");
    for (size_t i = 0; i < page_bytes.size(); ++i) {
        const uint64_t b = (uint64_t) a.cells() / kPage * page_bytes[i];
        if (!all(a.array(i), b, 0)) return fail("fresh pages are zero");
        if (cudaMemset(a.array(i), (int) (i + 1), (size_t) b) != cudaSuccess) return fail("write");
    }
    // back 200000 cells: the old cells kept, the new ones zero, the same addresses
    const int64_t c0 = a.cells();
    const size_t before = free_vram();
    const uint64_t add = a.grow_bytes(200000);
    if (add == 0 || !a.map(200000, err) || a.cells() < 200000) return fail("map more", err);
    if (before - free_vram() + (4u << 20) < add) return fail("VRAM taken");
    for (size_t i = 0; i < page_bytes.size(); ++i) {
        if (a.array(i) != base[i]) return fail("address moved");
        const uint64_t b0 = (uint64_t) c0 / kPage * page_bytes[i], b1 = (uint64_t) 200000 / kPage * page_bytes[i];
        if (!all(a.array(i), b0, (uint8_t) (i + 1))) return fail("old cells kept");
        if (!all(a.array(i) + b0, b1 - b0 - page_bytes[i], 0)) return fail("new cells zero");
    }
    // give back down to 10000: the VRAM back, the first cells as they were
    const size_t mid = free_vram();
    if (!a.unmap(10000, err) || a.cells() != c0) return fail("unmap", err);
    if (free_vram() - mid + (4u << 20) < add) return fail("VRAM not given back");
    for (size_t i = 0; i < page_bytes.size(); ++i)
        if (!all(a.array(i), (uint64_t) c0 / kPage * page_bytes[i], (uint8_t) (i + 1))) return fail("kept after unmap");
    // to nothing, then the whole context
    if (!a.unmap(0, err) || a.cells() != 0 || a.mapped_bytes() != 0) return fail("unmap all", err);
    if (!a.map(a.max_cells(), err) || a.cells() != a.max_cells()) return fail("map all", err);
    a.close();
    if (a.valid()) return fail("close");

    // a row array with a tail (the indexer's pooled keys: a row per page and two spare rows) and a table filled from
    // the host (the rope tables) beside a cache array
    {
        constexpr uint64_t kRow = 512, kTab = 128;
        std::vector<uint8_t> table((size_t) (kPages * kTab));
        for (size_t i = 0; i < table.size(); ++i) table[i] = (uint8_t) (i * 7 + 3);
        qwada::core::KvArena b;
        if (!b.open({kPage * 64, kRow, kPage * kTab / 64}, kPages, kPage, err, {0, 2 * kRow, 0})) return fail("open tail", err);
        b.set_contents(2, table);
        if (!b.map(1, err) || b.cells() < kPage) return fail("map one page", err);
        // the first page and the spare rows past it are backed
        if (!all(b.array(1), 3 * kRow, 0)) return fail("rows with a tail");
        const int64_t want = 10000;
        if (!b.map(want, err) || b.cells() < want) return fail("map tail", err);
        const uint64_t pages = (uint64_t) b.cells() / kPage;
        if (!all(b.array(1), (pages + 2) * kRow, 0)) return fail("tail rows backed");
        std::vector<uint8_t> got((size_t) (pages * kPage * kTab / 64));
        if (cudaMemcpy(got.data(), b.array(2), got.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return fail("read table");
        for (size_t i = 0; i < got.size(); ++i)
            if (got[i] != table[i]) return fail("table filled from the host");
        // given back and mapped again, the table is filled again; the cells count never runs ahead of the tail
        if (!b.unmap(0, err) || b.cells() != 0 || !b.map(want, err)) return fail("remap", err);
        if (cudaMemcpy(got.data(), b.array(2), got.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return fail("read table");
        for (size_t i = 0; i < got.size(); ++i)
            if (got[i] != table[i]) return fail("table refilled");
        if (!b.map(b.max_cells(), err) || b.cells() != b.max_cells() || !all(b.array(1), (kPages + 2) * kRow, 0))
            return fail("map all with a tail", err);
    }
    // on a grid, one deep map is given back to the first grid line at or above the cut, the cells below kept
    {
        constexpr int64_t kGrid = 128 * kPage;
        qwada::core::KvArena d;
        if (!d.open(page_bytes, kPages, kPage, err)) return fail("open grid", err);
        d.set_extent_cells(kGrid);
        if (!d.map(kGrid, err) || !d.map(8 * kGrid, err) || d.cells() < 8 * kGrid) return fail("map grid", err);
        if (cudaMemset(d.array(0), 0x5a, (size_t) (3 * kGrid / kPage * page_bytes[0])) != cudaSuccess) return fail("fill grid");
        if (!d.unmap(2 * kGrid + 1, err) || d.cells() != 3 * kGrid || d.mapped_bytes() != d.bytes_for(3 * kGrid))
            return fail("unmap to the grid", err);
        if (!all(d.array(0), 3 * kGrid / kPage * page_bytes[0], 0x5a)) return fail("kept below the grid line");
        qwada::core::KvArena one;
        if (!one.open(page_bytes, kPages, kPage, err) || !one.map(kGrid, err) || !one.map(8 * kGrid, err) ||
            !one.unmap(2 * kGrid + 1, err) || one.mapped_bytes() != one.bytes_for(8 * kGrid))
            return fail("one mapping per call stays", err);
    }
    // an array with a page count of its own (a streamed layer's pool) stops there while the others follow the cells; the
    // hook hears of a shrink while the pages are still there, and of a growth once they are
    {
        constexpr int64_t kGrid = 128 * kPage, kPool = 256;
        qwada::core::KvArena d;
        if (!d.open(page_bytes, kPages, kPage, err, {}, {kPool, kPool})) return fail("open capped", err);
        d.set_extent_cells(kGrid);
        std::vector<std::pair<int64_t, uint64_t>> heard;
        d.on_resize([&](int64_t pages) { heard.emplace_back(pages, d.mapped_bytes()); });
        if (!d.map(kGrid, err) || d.cells() != kGrid || heard.size() != 1 || heard[0].first != 128) return fail("map below the cap", err);
        const uint64_t small = d.mapped_bytes(), pool = d.bytes_for(kPool * kPage);
        // (the small arrays round up to a granule, so the cells may run past the ones asked for)
        if (!d.map(8 * kGrid, err) || d.cells() < 8 * kGrid || heard.size() != 2 || heard[1].first != d.cells() / kPage ||
            heard[1].second != d.mapped_bytes()) return fail("map past the cap", err);
        if (d.mapped_bytes() - pool >= 2 * 6 * kGrid / kPage * page_bytes[0] || d.grow_bytes(8 * kGrid) != 0 ||
            !d.map(d.max_cells(), err) || d.cells() != d.max_cells()) return fail("the capped arrays stopped", err);
        const uint64_t full = d.mapped_bytes();
        heard.clear();
        if (!d.unmap(kGrid, err) || d.cells() != kGrid || d.mapped_bytes() != small || heard.size() != 2 ||
            heard[0] != std::pair<int64_t, uint64_t>(128, full) || heard[1] != std::pair<int64_t, uint64_t>(128, small))
            return fail("unmap below the cap", err);
        if (!d.unmap(kGrid, err) || heard.size() != 2) return fail("an unmap of nothing is not heard", err);
    }
    // the pool's page count moves while the others keep the cells: lowered, only the pool's tail goes back and its
    // first pages stay as they were; raised, the cells wait for the pool, and a map brings its pages zeroed
    {
        constexpr int64_t kGrid = 128 * kPage;
        qwada::core::KvArena d;
        if (!d.open(page_bytes, kPages, kPage, err, {}, {kPages, kPages})) return fail("open pool", err);
        d.set_extent_cells(kGrid);
        int64_t heard = -1;
        d.on_resize([&](int64_t pages) { heard = pages; });
        if (!d.map(8 * kGrid, err) || heard < 8 * 128) return fail("map pool", err);
        const int64_t cells = d.cells();
        const uint64_t full = d.mapped_bytes();
        if (cudaMemset(d.array(0), 0x5a, (size_t) (8 * 128 * page_bytes[0])) != cudaSuccess) return fail("fill pool");
        d.set_pool_pages(3 * 128);
        if (d.cells() < cells || d.mapped_bytes() != full || d.grow_bytes(cells) != 0 || d.bytes_for(cells) >= full)
            return fail("a lower count maps nothing");
        if (!d.unmap(cells, err) || d.cells() < cells || d.mapped_bytes() != d.bytes_for(cells) || heard != 3 * 128 ||
            !all(d.array(0), 3 * 128 * page_bytes[0], 0x5a)) return fail("shrink pool", err);
        d.set_pool_pages(5 * 128);
        if (d.cells() >= cells || d.grow_bytes(cells) == 0 || !d.map(cells, err) || d.cells() < cells || heard != 5 * 128 ||
            !all(d.array(0), 3 * 128 * page_bytes[0], 0x5a) ||
            !all(d.array(0) + 3 * 128 * page_bytes[0], 2 * 128 * page_bytes[0], 0)) return fail("grow pool", err);
    }
    // RAM that address ranges hold by turns: backed bytes are the same for the CPU and the device and stay through a
    // growth, unbacked ones swallow writes, what one range gives back another gets, and a full pool changes nothing
    if (qwada::core::vmm::host_supported()) {
        using qwada::core::RamPool;
        RamPool pool;
        if (!pool.open(3 * qwada::core::vmm::granularity() - 5, err)) return fail("open RAM pool", err);
        const uint64_t g = pool.granule();
        RamPool::Range x, y;
        if (pool.free_bytes() != 3 * g || !x.open(pool, 4 * g, err) || !y.open(pool, 2 * g - 1, err)) return fail("open ranges", err);
        uint8_t* const px = x.data();
        if (cudaMemset(px, 0x77, 4 * g) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return fail("write unbacked");
        if (!x.resize(g + 1, err) || x.backed() != 2 * g || pool.free_bytes() != g || x.need(9 * g) != 4 * g) return fail("back", err);
        // (a fill takes one piece of RAM at a time)
        if (cudaMemset(px, 0x31, g) != cudaSuccess || cudaMemset(px + g, 0x31, g) != cudaSuccess ||
            cudaMemset(px + 2 * g, 0x31, 2 * g) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess)
            return fail("write backed");
        if (px[0] != 0x31 || px[2 * g - 1] != 0x31) return fail("the CPU reads what the device wrote");
        if (x.resize(4 * g, err) || x.backed() != 2 * g || pool.free_bytes() != g || px[2 * g - 1] != 0x31) return fail("a full pool");
        err.clear();
        if (!x.resize(3 * g, err) || pool.free_bytes() != 0 || y.resize(1, err)) return fail("the last granule", err);
        err.clear();
        std::memset(px + 2 * g, 0x42, (size_t) g);
        if (!all(px, 2 * g, 0x31) || !all(px + 2 * g, g, 0x42)) return fail("the device reads what the CPU wrote");
        if (!x.resize(g, err) || !y.resize(2 * g, err) || pool.free_bytes() != 0) return fail("move granules", err);
        std::memset(y.data(), 0x13, (size_t) (2 * g));
        if (cudaMemset(px + g, 0x55, 3 * g) != cudaSuccess || !all(px, g, 0x31) || !all(y.data(), 2 * g, 0x13) || x.data() != px)
            return fail("ranges apart");
        x.close();
        if (pool.free_bytes() != g) return fail("close range");
    }
    // Session growth can combine existing pools, table data shorter than its mapping and a fresh draft pool.
    {
        using qwada::core::KvArena;
        const uint64_t g = qwada::core::vmm::granularity();
        KvArena main_kv, draft;
        if (!main_kv.open({g, g}, 4, 1, err) || !draft.open({g}, 4, 1, err)) return fail("batch open", err);
        main_kv.set_extent_cells(1);
        draft.set_extent_cells(1);
        main_kv.set_contents(1, std::vector<uint8_t>(2 * g + 7, 0x3a));
        if (!main_kv.map(1, err) || cudaMemset(main_kv.array(0), 0x55, g) != cudaSuccess)
            return fail("initial KV", err);
        const std::vector<KvArena*> group{&main_kv, &draft};
        bool oom = true;
        if (!KvArena::map_all(group, 4, err, &oom) || oom || cudaStreamQuery(nullptr) != cudaSuccess)
            return fail("batch map", err);
        if (!all(main_kv.array(0), g, 0x55) || !all(main_kv.array(0) + g, 3 * g, 0) ||
            !all(main_kv.array(1), 2 * g + 7, 0x3a) || !all(main_kv.array(1) + 2 * g + 7, 2 * g - 7, 0) ||
            !all(draft.array(0), 4 * g, 0)) return fail("batch initialization");
        cudaStream_t other = nullptr;
        if (cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking) != cudaSuccess) return fail("create stream");
        const bool trimmed = cudaMemsetAsync(draft.array(0), 0x41, 4 * g, other) == cudaSuccess &&
                             KvArena::unmap_all(group, 1, err) && cudaStreamQuery(other) == cudaSuccess;
        cudaStreamDestroy(other);
        if (!trimmed || main_kv.cells() != 1 || draft.cells() != 1 || !KvArena::map_all(group, 4, err) ||
            !all(draft.array(0), g, 0x41) || !all(draft.array(0) + g, 3 * g, 0) ||
            !all(main_kv.array(1), 2 * g + 7, 0x3a)) return fail("batch shrink and regrow", err);
    }
    std::puts("kv arena: whole pages backed and zeroed on demand, given back past the cut, addresses fixed, mappings "
              "on a grid");
    return 0;
}
