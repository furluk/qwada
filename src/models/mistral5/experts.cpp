// src/models/mistral5/experts.cpp - see experts.hpp. The doorbell's thread is adapted from Basalt.
#include "models/mistral5/experts.hpp"

#include "qwada/core/expert_cache.hpp"
#include "qwada/core/load_progress.hpp"
#include "qwada/core/ram_load.hpp"
#include "qwada/log.hpp"
#include "qwada/models/mistral5/kernels.hpp"
#include "qwada/platform/compiler.hpp"
#include "qwada/platform/file.hpp"
#include "qwada/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace qwada::models::mistral5 {
namespace cpu = kernels::cpu;

namespace {
// The thread spins this long after its last visit or window, then naps a step at a time until the next.
constexpr std::chrono::milliseconds kSpin{20}, kNap{1};
constexpr int kReadThreads = 8;
constexpr const char* kArea = "qwada mistral5";
}  // namespace

struct Experts::Impl {
    ExpertOptions opt;
    int n_layers = 0, n_expert = 0, k = 0, width = 0;
    uint64_t blob_bytes = 0;
    uint8_t* ram = nullptr;
    core::RamPin pin;
    core::ExpertCache cache;
    bool placed = false;
    unsigned long long* d_tab = nullptr;   // [layer][n_expert]
    std::vector<uint8_t> on_card;          // [layer * n_expert + e]
    std::vector<uint8_t> layer_off;        // [layer]
    std::vector<std::pair<int32_t, int32_t>> held;   // [slot] its layer and expert
    int64_t draft_slots = 0, lent = 0;     // the drafter's slots, the first ones; the last slots lent
    cpu::NativeFmt fmt;
    std::unique_ptr<cpu::ExpertPool> pool;

    // mapped: the bell, the rows' inputs [kRows][width], the choices [pairs], the CPU's rows [pairs][width]
    MoeBell* bell = nullptr;
    uint32_t* seq = nullptr;   // device
    float* x_m = nullptr;
    int32_t* ids_m = nullptr;
    float* out_m = nullptr;
    uint8_t* acts = nullptr;   // [act_rows][kNativeActBytes]
    int act_rows = 0;
    std::vector<cpu::ExpertJobMulti> jobs;
    std::vector<int> job_of;

    std::thread server;
    std::atomic<bool> stop{false}, napping{false};
    std::atomic<uint32_t> wakes{0};
    std::atomic<int64_t> pairs_done{0};
    std::mutex nap_mu;
    std::condition_variable nap_cv;
    mutable std::mutex err_mu;
    std::string error;

    ~Impl() {
        if (server.joinable()) {
            std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
            stop.store(true, std::memory_order_seq_cst);
            {
                std::lock_guard<std::mutex> lk(nap_mu);
                nap_cv.notify_all();
            }
            server.join();
        }
        cache.close();
        if (seq) cudaFree(seq);
        if (d_tab) cudaFree(d_tab);
        for (void* p : {(void*) bell, (void*) x_m, (void*) ids_m, (void*) out_m})
            if (p) cudaFreeHost(p);
        if (acts) platform::free_aligned(acts);
        if (ram) {
            core::unpin_ram(ram, pin);
            platform::free_aligned(ram);
        }
    }

    const uint8_t* blob(int layer, int e) const { return ram + ((size_t) layer * n_expert + e) * blob_bytes; }

    void fail(const std::string& why) {
        {
            std::lock_guard<std::mutex> lk(err_mu);
            if (error.empty()) error = why;
        }
        log::error(kArea, "CPU experts: %s", why.c_str());
        std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
    }

    // The layer's pairs without a VRAM copy into their mapped rows, each expert's rows in jobs of up to cpu::MAXT.
    void run(int layer, int rows) {
        if (layer >= n_layers || rows > kRows) {
            fail("a request outside the model");
            return;
        }
        const size_t base = (size_t) layer * n_expert;
        std::fill(job_of.begin(), job_of.end(), -1);
        bool quant[kRows] = {};
        int nj = 0;
        int64_t done = 0;
        for (int p = 0; p < rows * k; ++p) {
            const int e = ids_m[p], r = p / k;
            if (e < 0 || e >= n_expert || on_card[base + e]) continue;
            int& j = job_of[(size_t) e];
            if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                j = nj++;
                jobs[(size_t) j] = cpu::ExpertJobMulti{};
                jobs[(size_t) j].blob = blob(layer, e);
            }
            cpu::ExpertJobMulti& job = jobs[(size_t) j];
            job.nact[job.nt] = acts + (size_t) r * cpu::kNativeActBytes;
            job.out[job.nt++] = out_m + (size_t) p * width;
            quant[r] = true;
            ++done;
        }
        for (int r = 0; r < rows; ++r)
            if (quant[r]) cpu::native_quant_act(fmt, x_m + (size_t) r * width, acts + (size_t) r * cpu::kNativeActBytes);
        if (nj > 0) pool->run_split_multi_native(fmt, jobs.data(), nj);
        pairs_done.fetch_add(done, std::memory_order_relaxed);
    }

    void serve() {
        std::atomic_ref<uint32_t> ring(bell->ring), ticket(bell->ticket), fin(bell->done);
        auto busy = std::chrono::steady_clock::now();
        uint32_t seen = wakes.load(std::memory_order_relaxed), spins = 0;
        for (;;) {
            if (const uint32_t w = ring.load(std::memory_order_acquire)) {
                const uint32_t visit = ticket.load(std::memory_order_relaxed);
                ring.store(0, std::memory_order_relaxed);
                run((int) (w >> 8 & 0xffu), (int) (w >> 16));
                fin.store(visit, std::memory_order_release);
                busy = std::chrono::steady_clock::now();
                continue;
            }
            if (stop.load(std::memory_order_relaxed)) return;
            platform::cpu_relax();
            if ((++spins & 63u) != 0) continue;
            const auto now = std::chrono::steady_clock::now();
            if (const uint32_t wk = wakes.load(std::memory_order_acquire); wk != seen) {
                seen = wk;
                busy = now;
            }
            if (now - busy < kSpin) continue;
            std::unique_lock<std::mutex> lk(nap_mu);
            napping.store(true, std::memory_order_seq_cst);
            nap_cv.wait_for(lk, kNap, [&] {
                return wakes.load(std::memory_order_seq_cst) != seen || stop.load(std::memory_order_relaxed) ||
                       ring.load(std::memory_order_acquire) != 0;
            });
            napping.store(false, std::memory_order_relaxed);
        }
    }

    // The order experts get their VRAM copies in.
    bool order(int draft_layer, std::vector<std::pair<int32_t, int32_t>>& out, std::string& err) const {
        std::vector<std::pair<int32_t, int32_t>> ranked;
        if (!opt.profile.empty()) {
            int64_t slots = 0;
            // the profile ranks the drafter's layer too
            std::string e;
            if (!core::read_expert_profile(core::FileRange(opt.profile), n_layers, n_expert, ranked, slots, e) &&
                !core::read_expert_profile(core::FileRange(opt.profile), n_layers + 1, n_expert, ranked, slots, e)) {
                err = "expert profile " + opt.profile + ": " + e;
                return false;
            }
        }
        // The profile's order holds inside a layer: every layer's first, then every layer's second...
        std::vector<int> depth((size_t) n_layers + 1, 0);
        std::vector<std::pair<int, size_t>> turn;
        for (size_t i = 0; i < ranked.size(); ++i) turn.emplace_back(depth[(size_t) ranked[i].first]++, i);
        std::stable_sort(turn.begin(), turn.end());
        std::vector<uint8_t> seen((size_t) n_layers * n_expert, 0);
        const auto add = [&](int l, int e) {
            if (l < 0 || l >= n_layers || e < 0 || e >= n_expert || seen[(size_t) l * n_expert + e]) return;
            seen[(size_t) l * n_expert + e] = 1;
            out.emplace_back(l, e);
        };
        if (draft_layer >= 0)
            for (int e = 0; e < n_expert; ++e) add(draft_layer, e);
        for (const auto& [d, i] : turn) add(ranked[i].first, ranked[i].second);
        for (int e = 0; e < n_expert; ++e)
            for (int l = 0; l < n_layers; ++l) add(l, e);
        return true;
    }
};

Experts::Experts() : impl_(std::make_unique<Impl>()) {}
Experts::~Experts() = default;

bool Experts::load(const std::string& path, const Pack& pack, const ExpertOptions& o, std::string& err) {
    Impl& p = *impl_;
    const Geometry& g = pack.geo;
    p.opt = o;
    p.n_layers = (int) pack.experts.size();
    p.n_expert = g.n_expert;
    p.k = g.n_used;
    p.width = g.n_latent;
    p.blob_bytes = pack.experts.front().blob_bytes;
    for (const ExpertLayer& l : pack.experts)
        if (l.blob_bytes != p.blob_bytes) {
            err = "experts.layout: the layers' blobs differ in size";
            return false;
        }
    if (!cpu::native_fmt(pack.experts.front().gu_type, pack.experts.front().d_type, g.n_latent, g.n_ff_exp, p.fmt, err)) return false;
    cpu::native_fmt_gateless(p.fmt, g.clamp);
    if (p.fmt.bytes != p.blob_bytes) {
        err = "experts.layout: a blob is not an [up | down] expert of the geometry";
        return false;
    }
    const uint64_t layer_bytes = p.blob_bytes * p.n_expert, bytes = layer_bytes * p.n_layers;
    bool known = false;
    const uint64_t room = platform::ram_budget(&known);
    if (known && room < bytes + core::pin_tracking_bytes(bytes)) {
        err = "the experts need " + std::to_string(bytes >> 20) + " MiB of RAM, " + std::to_string(room >> 20) +
              " MiB available above --ram-reserve-mib";
        return false;
    }
    if (!(p.ram = core::alloc_ram(bytes))) {
        err = "no memory for the experts";
        return false;
    }
    core::RamGrid grid;
    grid.n_layers = p.n_layers;
    grid.n_expert = p.n_expert;
    grid.file_base = pack.experts_range.offset;
    std::vector<uint64_t> offsets((size_t) p.n_layers * p.n_expert), bounds;
    for (int l = 0; l < p.n_layers; ++l) {
        grid.layer_offset.push_back(pack.experts[(size_t) l].offset);
        grid.blob_bytes.push_back(p.blob_bytes);
        bounds.push_back((uint64_t) l * layer_bytes);
    }
    bounds.push_back(bytes);
    for (size_t i = 0; i < offsets.size(); ++i) offsets[i] = i * p.blob_bytes;
    core::LoadProgress prog("ram", bytes);
    core::RamLoad load;
    load.fd = platform::open_fd_utf8(path);
    if (load.fd < 0) {
        err = "cannot open " + path;
        return false;
    }
    load.threads = kReadThreads;
    load.progress = &prog;
    load.groups = core::ram_arena_runs(grid, p.ram, offsets, ~uint64_t{0}, std::vector<uint8_t>(offsets.size(), 0));
    core::RamLoadStats st;
    const bool ok = core::read_ram_runs(load, st, err);
    platform::close_fd(load.fd);
    if (!ok) return false;
    p.pin = core::pin_ram(p.ram, bytes, bytes, bounds, false);
    prog.finish();
    log::info(kArea, "experts: %.2f GiB in RAM (%.2f GiB pinned), read in %.1f s", (double) bytes / 1073741824.0,
              (double) p.pin.registered_bytes / 1073741824.0, st.seconds);
    return true;
}

bool Experts::place(int draft_layer, std::string& err) {
    Impl& p = *impl_;
    if (p.placed) return true;
    const size_t n = (size_t) p.n_layers * p.n_expert, pairs = (size_t) kRows * p.k;
    const unsigned mapped = cudaHostAllocMapped | cudaHostAllocPortable;
    p.act_rows = kRows;
    p.acts = static_cast<uint8_t*>(platform::alloc_aligned((size_t) kRows * cpu::kNativeActBytes, 64));
    if (!p.acts || cudaMalloc(&p.d_tab, n * sizeof(unsigned long long)) != cudaSuccess ||
        cudaMalloc(&p.seq, 64) != cudaSuccess || cudaMemset(p.seq, 0, 64) != cudaSuccess ||
        cudaHostAlloc((void**) &p.bell, sizeof(MoeBell), mapped) != cudaSuccess ||
        cudaHostAlloc((void**) &p.x_m, (size_t) kRows * p.width * 4, mapped) != cudaSuccess ||
        cudaHostAlloc((void**) &p.ids_m, pairs * 4, mapped) != cudaSuccess ||
        cudaHostAlloc((void**) &p.out_m, pairs * p.width * 4, mapped) != cudaSuccess) {
        cudaGetLastError();
        err = "no memory for the experts' tables";
        return false;
    }
    *p.bell = MoeBell{};
    p.jobs.resize(pairs);
    p.job_of.assign((size_t) p.n_expert, -1);

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    int64_t slots = std::max<int64_t>(0, ((int64_t) free_b - p.opt.reserve_bytes) / (int64_t) p.blob_bytes);
    if (p.opt.slots > 0) slots = std::min<int64_t>(slots, p.opt.slots);
    slots = std::min<int64_t>(slots, (int64_t) n);
    std::vector<unsigned long long> tab(n, 0);
    p.on_card.assign(n, 0);
    p.layer_off.assign((size_t) p.n_layers, 0);
    if (slots > 0) {
        std::vector<std::pair<int32_t, int32_t>> order;
        if (!p.order(draft_layer, order, err)) return false;
        p.draft_slots = draft_layer >= 0 ? std::min<int64_t>(slots, p.n_expert) : 0;
        p.cache.allow_past_free(-p.opt.reserve_bytes);
        if (!p.cache.open(slots, p.n_layers, p.n_expert, (int64_t) p.blob_bytes, err)) return false;
        int device = 0;
        cudaGetDevice(&device);
        core::LoadProgress prog("cuda" + std::to_string(device), (uint64_t) slots * p.blob_bytes, true);
        for (int64_t i = 0; i < slots; ++i) {
            const auto [l, e] = order[(size_t) i];
            const int32_t slot = p.cache.admit(l, e);
            if (slot < 0 || !p.cache.fill_slot_queued(slot, p.blob(l, e), err)) return false;
            tab[(size_t) l * p.n_expert + e] = (unsigned long long) p.cache.device_slot(slot);
            p.on_card[(size_t) l * p.n_expert + e] = 1;
            p.held.emplace_back(l, e);
            prog.add(p.blob_bytes);
        }
        if (!p.cache.sync_queued(err)) return false;
        prog.finish();
        for (const int64_t s : {(int64_t) 0, slots - 1}) {
            const auto [l, e] = order[(size_t) s];
            if (!p.cache.verify_slot(p.cache.slot_of(l, e), p.blob(l, e), err)) return false;
        }
    }
    if (cudaMemcpy(p.d_tab, tab.data(), n * sizeof(unsigned long long), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "writing the experts' table failed";
        return false;
    }
    bool off = false;
    for (size_t i = 0; i < n; ++i)
        if (!p.on_card[i]) p.layer_off[i / (size_t) p.n_expert] = 1, off = true;
    if (off) {
        const int cores = (int) cpu::physical_cores(true, p.opt.pool_affinity).size();
        p.pool = std::make_unique<cpu::ExpertPool>(p.opt.pool_workers > 0 ? p.opt.pool_workers : std::max(1, cores - 1),
                                                   p.opt.pool_affinity);
        p.server = std::thread([&p] { p.serve(); });
    }
    p.placed = true;
    log::info(kArea, "experts: %lld of %lld in VRAM (%.2f GiB), %d pool workers", (long long) slots, (long long) n,
              (double) slots * (double) p.blob_bytes / 1073741824.0, p.pool ? p.pool->workers() : 0);
    return true;
}

int64_t Experts::slots() const { return impl_->cache.valid() ? impl_->cache.slots() : 0; }
bool Experts::off_card(int layer) const { return impl_->layer_off[(size_t) layer] != 0; }
const unsigned long long* Experts::table(int layer) const { return impl_->d_tab + (size_t) layer * impl_->n_expert; }

int64_t Experts::blob_bytes() const { return (int64_t) impl_->blob_bytes; }
int64_t Experts::lendable() const { return slots() - impl_->draft_slots; }

int Experts::most_off(int64_t slots) const {
    const Impl& p = *impl_;
    std::vector<int> on((size_t) p.n_layers, 0);
    for (size_t i = 0; i + (size_t) slots < p.held.size(); ++i) ++on[(size_t) p.held[i].first];
    return p.n_expert - *std::min_element(on.begin(), on.end());
}

uint8_t* Experts::lend(int64_t slots) {
    impl_->lent = slots;
    return slots > 0 ? impl_->cache.device_slot((int32_t) (this->slots() - slots)) : nullptr;
}

bool Experts::restore(std::string& err) {
    Impl& p = *impl_;
    for (; p.lent > 0; --p.lent) {
        const int64_t slot = slots() - p.lent;
        const auto [l, e] = p.held[(size_t) slot];
        if (!p.cache.fill_slot_queued((int32_t) slot, p.blob(l, e), err)) return false;
    }
    return !p.cache.valid() || p.cache.sync_queued(err);
}

const uint8_t* Experts::copy(int layer, int e) const {
    const Impl& p = *impl_;
    if (!p.cache.valid()) return nullptr;
    const int32_t slot = p.cache.slot_of(layer, e);
    return slot < 0 || slot >= slots() - p.lent ? nullptr : p.cache.device_slot(slot);
}

const uint8_t* Experts::host(int layer, int e) const { return impl_->blob(layer, e); }

bool Experts::has_cpu() const { return impl_->pool != nullptr; }

void Experts::compute(int layer, const std::vector<Share>& shares, const int32_t* rows, int n_rows, const float* x, float* out) {
    Impl& p = *impl_;
    if (shares.empty()) return;
    if (n_rows > p.act_rows) {
        void* more = platform::alloc_aligned((size_t) n_rows * cpu::kNativeActBytes, 64);
        if (!more) throw std::runtime_error("no memory for the CPU experts' rows");
        platform::free_aligned(std::exchange(p.acts, static_cast<uint8_t*>(more)));
        p.act_rows = n_rows;
    }
    std::vector<uint8_t> quant((size_t) n_rows, 0);
    std::vector<cpu::ExpertJobMulti> jobs;
    for (const Share& s : shares)
        for (int i = 0; i < s.n; ++i) {
            if (i % cpu::MAXT == 0) jobs.emplace_back().blob = p.blob(layer, s.e);
            cpu::ExpertJobMulti& j = jobs.back();
            const int r = rows[s.first + i];
            uint8_t* act = p.acts + (size_t) r * cpu::kNativeActBytes;
            if (!std::exchange(quant[(size_t) r], (uint8_t) 1)) cpu::native_quant_act(p.fmt, x + (size_t) r * p.width, act);
            j.nact[j.nt] = act;
            j.out[j.nt++] = out + (size_t) (s.first + i) * p.width;
        }
    p.pool->run_split_multi_native(p.fmt, jobs.data(), (int) jobs.size(), true);
}

void Experts::ring(int layer, int rows, const float* x, const int32_t* ids, void* stream) {
    Impl& p = *impl_;
    moe_ring(ids, rows, p.k, table(layer), x, p.width, layer, p.x_m, p.ids_m, p.bell, p.seq, stream);
}

void Experts::merge(int layer, int rows, const int32_t* ids, float* out, bool wait, void* stream) {
    Impl& p = *impl_;
    moe_merge(ids, rows, p.k, table(layer), p.out_m, out, p.width, p.bell, p.seq, wait, stream);
}

void Experts::wake() {
    Impl& p = *impl_;
    if (!p.server.joinable()) return;
    p.wakes.fetch_add(1, std::memory_order_seq_cst);
    if (p.napping.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> lk(p.nap_mu);
        p.nap_cv.notify_one();
    }
}

bool Experts::failed(std::string& err) const {
    std::lock_guard<std::mutex> lk(impl_->err_mu);
    if (impl_->error.empty()) return false;
    err = impl_->error;
    return true;
}

int64_t Experts::cpu_pairs() const { return impl_->pairs_done.load(std::memory_order_relaxed); }

}  // namespace qwada::models::mistral5
