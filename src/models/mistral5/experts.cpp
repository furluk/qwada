// src/models/mistral5/experts.cpp - see experts.hpp. The doorbell's thread is adapted from Basalt.
#include "models/mistral5/experts.hpp"

#include "models/mistral5/placement.hpp"
#include "qwada/core/expert_cache.hpp"
#include "qwada/core/load_progress.hpp"
#include "qwada/core/ram_load.hpp"
#include "qwada/kernels/cpu/mxfp4_cols.hpp"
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
constexpr int kFills = 128, kSwaps = 32;   // the copies started beside a window: into free slots, and in exchange
constexpr float kDownWorth = 0.3f;   // what a down half's copy saves the CPU by columns, of what an up half's does
constexpr const char* kArea = "qwada mistral5";
}  // namespace

struct Experts::Impl {
    ExpertOptions opt;
    int n_layers = 0, n_expert = 0, k = 0, width = 0;
    uint64_t blob_bytes = 0, half = 0;
    uint8_t* ram = nullptr;
    core::RamPin pin;
    uint8_t* cols = nullptr;       // [layer][n_expert] the down rows by columns for the CPU (null: no room), not the drafter's
    size_t cols_bytes = 0;         // an expert's
    core::ExpertCache cache;
    bool placed = false;
    unsigned long long *d_tab = nullptr, *tab = nullptr;   // [layer][kParts][n_expert] VRAM addresses: the card's, and pinned
    bool tab_old = false, d_old = false;   // both lack changes; the card's lacks the pinned one's
    std::vector<uint8_t> layer_off;        // [layer]
    Placement where;
    bool lent = false;                     // slots are lent: the copies stay where they are
    int64_t given = 0, free_low = 0;       // set_low(): the VRAM the driver has back, and what was free then
    int64_t draft_slots = 0;               // the drafter's slots, the first ones
    std::vector<Placement::Move> coming;   // the copies on their way, until arrived
    cudaStream_t copy = nullptr;
    cudaEvent_t arrived = nullptr;
    // the windows' rows since the last turn(), written by the CPU's thread
    std::vector<int32_t> seen;             // [layer][n_expert]
    std::vector<int64_t> seen_rows;        // [layer]
    cpu::NativeFmt fmt;
    std::unique_ptr<cpu::ExpertPool> pool;

    // mapped: the bell, the rows' inputs [kRows][width], the choices [pairs], the pairs' hidden rows, the CPU's rows [pairs][width]
    MoeBell* bell = nullptr;
    uint32_t* seq = nullptr;   // device: the tickets' number and, a cache line on, moe_hidden's count
    float* x_m = nullptr;
    int32_t* ids_m = nullptr;
    uint8_t* hidden_m = nullptr;
    float* out_m = nullptr;
    uint8_t* acts = nullptr;   // [act_rows][kNativeActBytes]
    int act_rows = 0;
    std::vector<cpu::ExpertJobMulti> prompt_jobs;   // start()'s, the first `started` with the pool
    int started = 0;
    size_t hidden_bytes = 0;   // a pair's row of hidden_m
    std::vector<cpu::ExpertJobMulti> jobs, down_jobs;   // whole experts, and those whose hidden rows the card hands over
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
        if (copy) {
            cudaStreamSynchronize(copy);
            cudaStreamDestroy(copy);
        }
        if (arrived) cudaEventDestroy(arrived);
        cache.close();
        if (seq) cudaFree(seq);
        if (d_tab) cudaFree(d_tab);
        for (void* p : {(void*) bell, (void*) x_m, (void*) ids_m, (void*) hidden_m, (void*) out_m, (void*) tab})
            if (p) cudaFreeHost(p);
        if (acts) platform::free_aligned(acts);
        if (cols) platform::free_aligned(cols);
        if (ram) {
            core::unpin_ram(ram, pin);
            platform::free_aligned(ram);
        }
    }

    const uint8_t* blob(int layer, int e) const { return ram + ((size_t) layer * n_expert + e) * blob_bytes; }
    const uint8_t* columns(int layer, int e) const { return cols ? cols + ((size_t) layer * n_expert + e) * cols_bytes : nullptr; }
    cpu::ExpertJobMulti job(int layer, int e) const {
        cpu::ExpertJobMulti j;
        j.blob = blob(layer, e);
        j.down_cols = columns(layer, e);
        return j;
    }
    // The hidden values are mostly zero: by columns the CPU reads the others' weights alone.
    void by_columns(int layers, int threads) {
        const int in = (int) fmt.n_ff, out = (int) fmt.n_embd;
        if (!cpu::mxfp4_cols_fits(in, out)) return;
        cols_bytes = cpu::mxfp4_cols_bytes(in, out);
        const size_t n = (size_t) layers * n_expert, bytes = n * cols_bytes;
        bool known = false;
        const uint64_t room = platform::ram_budget(&known);
        if ((known && room < bytes) || !(cols = core::alloc_ram(bytes))) {
            log::info(kArea, "experts: no RAM for the CPU's copy by columns (%.2f GiB)", (double) bytes / 1073741824.0);
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::atomic<size_t> next{0};
        std::vector<std::thread> pack;
        for (int t = 0; t < threads; ++t)
            pack.emplace_back([&] {
                for (size_t i; (i = next.fetch_add(1)) < n;)
                    cpu::mxfp4_cols_pack(ram + i * blob_bytes + fmt.down_off, fmt.d_row, in, out, cols + i * cols_bytes);
            });
        for (std::thread& t : pack) t.join();
        log::info(kArea, "experts: the CPU's copy by columns, %.2f GiB in RAM, %.1f s", (double) bytes / 1073741824.0,
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }

    const uint8_t* half_of(int layer, int item) const { return blob(layer, item / kParts) + (size_t) (item % kParts) * half; }
    unsigned long long* table(int layer) const { return tab + (size_t) layer * kParts * n_expert; }
    void enter(int l, int e) {
        unsigned long long* t = table(l) + e;
        for (int i = 0; i < kParts; ++i) {
            const int32_t s = where.slot_of(l, e * kParts + i);
            t[(size_t) i * n_expert] = s < 0 || (i > 0 && t[0] == 0) ? 0 : (unsigned long long) cache.device_slot(s);
        }
    }
    void sync_table() {
        for (int l = 0; l < n_layers; ++l)
            for (int e = 0; e < n_expert; ++e) enter(l, e);
        tab_old = false, d_old = true;
    }
    bool moving() const { return pool && !opt.frozen; }
    void start(std::vector<Placement::Move> moves) {
        if (moves.empty()) return;
        coming = std::move(moves);
        for (const Placement::Move& m : coming)
            cudaMemcpyAsync(cache.device_slot(m.slot), half_of(m.layer, m.e), half, cudaMemcpyHostToDevice, copy);
        cudaEventRecord(arrived, copy);
    }
    // No window is running: the CPU's thread and the last upload are done with the pinned table.
    void land() {
        where.done(coming);
        for (const Placement::Move& m : coming) {
            enter(m.layer, m.e / kParts);
            if (m.out >= 0) enter(m.layer, m.out / kParts);
        }
        coming.clear();
        d_old = true;
    }

    void fail(const std::string& why) {
        {
            std::lock_guard<std::mutex> lk(err_mu);
            if (error.empty()) error = why;
        }
        log::error(kArea, "CPU experts: %s", why.c_str());
        std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
    }

    // The hidden rows of visit `visit` are in; false when the engine stops or gives up.
    bool handed(uint32_t visit) const {
        std::atomic_ref<uint32_t> hidden(bell->hidden), abort(bell->abort);
        for (uint32_t spins = 0; hidden.load(std::memory_order_acquire) != visit; platform::cpu_relax())
            if ((++spins & 255u) == 0 && (abort.load(std::memory_order_relaxed) || stop.load(std::memory_order_relaxed))) return false;
        return true;
    }

    // The layer's pairs without a whole VRAM copy into their mapped rows, each expert's rows in jobs of up to cpu::MAXT.
    void run(int layer, int rows, uint32_t visit) {
        if (layer >= n_layers || rows > kRows) {
            fail("a request outside the model");
            return;
        }
        const size_t base = (size_t) layer * n_expert;
        const unsigned long long *up = table(layer), *down = up + n_expert;
        seen_rows[(size_t) layer] += rows;
        std::fill(job_of.begin(), job_of.end(), -1);
        bool quant[kRows] = {};
        int nj = 0, nd = 0;
        int64_t done = 0;
        for (int p = 0; p < rows * k; ++p) {
            const int e = ids_m[p], r = p / k;
            if (e < 0 || e >= n_expert) continue;
            ++seen[base + e];
            if (down[e]) continue;
            const bool whole = !up[e];
            std::vector<cpu::ExpertJobMulti>& to = whole ? jobs : down_jobs;
            int& j = job_of[(size_t) e];
            if (j < 0 || to[(size_t) j].nt == cpu::MAXT) {
                j = whole ? nj++ : nd++;
                to[(size_t) j] = this->job(layer, e);
            }
            cpu::ExpertJobMulti& job = to[(size_t) j];
            if (whole) job.nact[job.nt] = acts + (size_t) r * cpu::kNativeActBytes;
            else job.hidden[job.nt] = hidden_m + (size_t) p * hidden_bytes;
            job.out[job.nt++] = out_m + (size_t) p * width;
            if (whole) quant[r] = true, ++done;
        }
        for (int r = 0; r < rows; ++r)
            if (quant[r]) cpu::native_quant_act(fmt, x_m + (size_t) r * width, acts + (size_t) r * cpu::kNativeActBytes);
        std::copy_n(down_jobs.begin(), nd, jobs.begin() + nj);
        struct Visit {
            const Impl* self;
            uint32_t ticket;
        } wait{this, visit};
        pool->run_split_multi_native(fmt, jobs.data(), nj + nd, false,
                                     {[](void* at) { return static_cast<Visit*>(at)->self->handed(static_cast<Visit*>(at)->ticket); }, &wait});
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
                run((int) (w >> 8 & 0xffu), (int) (w >> 16), visit);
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
    p.half = p.blob_bytes / kParts;
    if (p.fmt.down_off != p.half) {
        err = "experts.layout: a blob's halves differ in size";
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
    p.hidden_bytes = moe_hidden_row_bytes((int) p.fmt.n_ff);
    p.acts = static_cast<uint8_t*>(platform::alloc_aligned((size_t) kRows * cpu::kNativeActBytes, 64));
    if (!p.acts || cudaMalloc(&p.d_tab, n * kParts * sizeof(unsigned long long)) != cudaSuccess ||
        cudaHostAlloc((void**) &p.tab, n * kParts * sizeof(unsigned long long), cudaHostAllocDefault) != cudaSuccess ||
        cudaStreamCreateWithFlags(&p.copy, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&p.arrived, cudaEventDisableTiming) != cudaSuccess ||
        cudaMalloc(&p.seq, 128) != cudaSuccess || cudaMemset(p.seq, 0, 128) != cudaSuccess ||
        cudaHostAlloc((void**) &p.bell, sizeof(MoeBell), mapped) != cudaSuccess ||
        cudaHostAlloc((void**) &p.x_m, (size_t) kRows * p.width * 4, mapped) != cudaSuccess ||
        cudaHostAlloc((void**) &p.ids_m, pairs * 4, mapped) != cudaSuccess ||
        cudaHostAlloc((void**) &p.hidden_m, pairs * p.hidden_bytes, mapped) != cudaSuccess ||
        cudaHostAlloc((void**) &p.out_m, pairs * p.width * 4, mapped) != cudaSuccess) {
        cudaGetLastError();
        err = "no memory for the experts' tables";
        return false;
    }
    *p.bell = MoeBell{};
    p.jobs.resize(pairs);
    p.down_jobs.resize(pairs);
    p.job_of.assign((size_t) p.n_expert, -1);

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    int64_t slots = std::max<int64_t>(0, ((int64_t) free_b - p.opt.reserve_bytes) / (int64_t) p.half);
    if (p.opt.slots > 0) slots = std::min<int64_t>(slots, (int64_t) p.opt.slots * kParts);
    slots = std::min<int64_t>(slots, (int64_t) n * kParts);
    p.seen.assign(n, 0);
    p.seen_rows.assign((size_t) p.n_layers, 0);
    p.draft_slots = draft_layer >= 0 ? std::min<int64_t>(slots, (int64_t) p.n_expert * kParts) : 0;
    std::vector<std::pair<int32_t, int32_t>> order;
    if (!p.order(draft_layer, order, err)) return false;
    const bool off = slots < (int64_t) n * kParts || (p.opt.elastic && slots > 0);
    const int64_t spare = off && !p.opt.frozen && slots - p.draft_slots > kSwaps * p.n_layers ? kSwaps : 0, filled = slots - spare;
    if (off) {
        const int cores = (int) cpu::physical_cores(true, p.opt.pool_affinity).size();
        p.pool = std::make_unique<cpu::ExpertPool>(p.opt.pool_workers > 0 ? p.opt.pool_workers : std::max(1, cores - 1),
                                                   p.opt.pool_affinity);
        p.by_columns(draft_layer >= 0 ? draft_layer : p.n_layers, p.pool->workers());
    }
    p.where.init(p.n_layers, p.n_expert, order, slots, p.draft_slots, spare, kParts, p.cols ? kDownWorth : 1.0f);
    if (slots > 0) {
        p.cache.allow_past_free(-p.opt.reserve_bytes);
        if (p.opt.elastic) p.cache.set_elastic_tail((slots - p.draft_slots) * (int64_t) p.half);
        if (!p.cache.open(slots, p.n_layers, p.n_expert * kParts, (int64_t) p.half, err)) return false;
        int device = 0;
        cudaGetDevice(&device);
        core::LoadProgress::plan(core::LoadProgress::cuda(device), (uint64_t) filled * p.half, true);
        core::LoadProgress prog(core::LoadProgress::cuda(device), (uint64_t) filled * p.half, true);
        std::vector<const uint8_t*> from((size_t) slots, nullptr);
        for (int l = 0; l < p.n_layers; ++l)
            for (int i = 0; i < p.n_expert * kParts; ++i)
                if (const int32_t s = p.where.slot_of(l, i); s >= 0) from[(size_t) s] = p.half_of(l, i);
        for (int64_t i = 0; i < filled; ++i) {
            if (!p.cache.fill_slot_queued((int32_t) i, from[(size_t) i], err)) return false;
            prog.add(p.half);
        }
        if (!p.cache.sync_queued(err)) return false;
        prog.finish();
        for (const int64_t s : {(int64_t) 0, filled - 1})
            if (!p.cache.verify_slot((int32_t) s, from[(size_t) s], err)) return false;
    }
    p.sync_table();
    if (cudaMemcpy(p.d_tab, p.tab, n * kParts * sizeof(unsigned long long), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "writing the experts' table failed";
        return false;
    }
    // a layer whose experts all have copies may lose some to a loan
    p.layer_off.assign((size_t) p.n_layers, off);
    if (draft_layer >= 0) p.layer_off[(size_t) draft_layer] = p.draft_slots < (int64_t) p.n_expert * kParts;
    if (off) {
        p.server = std::thread([&p] { p.serve(); });
    }
    p.placed = true;
    log::info(kArea, "experts: %lld of %lld halves in VRAM (%.2f GiB), %d pool workers", (long long) filled, (long long) n * kParts,
              (double) filled * (double) p.half / 1073741824.0, p.pool ? p.pool->workers() : 0);
    return true;
}

int64_t Experts::slots() const { return impl_->cache.valid() ? impl_->cache.slots() : 0; }
bool Experts::off_card(int layer) const { return impl_->layer_off[(size_t) layer] != 0; }
const unsigned long long* Experts::table(int layer) const { return impl_->d_tab + (size_t) layer * kParts * impl_->n_expert; }

int64_t Experts::slot_bytes() const { return (int64_t) impl_->half; }
int64_t Experts::lendable() const { return slots() - impl_->draft_slots; }

int Experts::most_off(int64_t slots) const { return impl_->where.most_off(slots); }

void Experts::turn() {
    Impl& p = *impl_;
    if (!p.moving()) return;
    // the last window's `done` publishes the thread's counts
    std::atomic_ref<uint32_t>(p.bell->done).load(std::memory_order_acquire);
    for (int l = 0; l < p.n_layers; ++l) {
        if (p.seen_rows[(size_t) l] == 0) continue;
        int32_t* c = p.seen.data() + (size_t) l * p.n_expert;
        p.where.saw(l, c, std::exchange(p.seen_rows[(size_t) l], 0));
        std::fill(c, c + p.n_expert, 0);
    }
    if (!p.coming.empty() && cudaEventQuery(p.arrived) == cudaSuccess) p.land();
}

void Experts::ready(void* stream) {
    Impl& p = *impl_;
    if (p.tab_old) p.sync_table();
    if (std::exchange(p.d_old, false))
        cudaMemcpyAsync(p.d_tab, p.tab, (size_t) p.n_layers * p.n_expert * kParts * 8, cudaMemcpyHostToDevice, (cudaStream_t) stream);
    if (!p.server.joinable()) return;
    p.wakes.fetch_add(1, std::memory_order_seq_cst);
    if (p.napping.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> lk(p.nap_mu);
        p.nap_cv.notify_one();
    }
}

void Experts::bring_in() {
    Impl& p = *impl_;
    if (!p.moving() || p.lent || !p.coming.empty()) return;
    std::vector<Placement::Move> m = p.where.fills(kFills);
    p.start(m.empty() ? p.where.swaps(kSwaps) : std::move(m));
}

void Experts::saw(int layer, const int32_t* counts, int rows) {
    if (impl_->moving()) impl_->where.saw(layer, counts, rows);
}

std::vector<int> Experts::likely(int layer, int most) const { return impl_->where.missing(layer, most); }

Placement::Holders Experts::holders(int layer, const int32_t* counts) const {
    return impl_->moving() ? impl_->where.holders(layer, counts) : Placement::Holders{};
}

uint8_t* Experts::claim(int layer, int e, int part, Placement::Holders& holders) {
    Impl& p = *impl_;
    const int32_t s = p.moving() ? p.where.claim(layer, e * kParts + part, holders) : -1;
    if (s < 0) return nullptr;
    p.tab_old = true;
    return p.cache.device_slot(s);
}

bool Experts::settle(std::string& err) {
    Impl& p = *impl_;
    if (p.coming.empty()) return true;
    if (cudaEventSynchronize(p.arrived) != cudaSuccess) {
        err = "copying experts to VRAM failed";
        return false;
    }
    p.land();
    return true;
}

uint64_t Experts::spare(int64_t least) const {
    const Impl& p = *impl_;
    if (!p.cache.valid()) return UINT64_MAX;
    const int64_t granule = (int64_t) core::vmm::granularity(), mapped = p.cache.mapped_bytes();
    if (granule < 1) return 0;
    const int64_t kept = std::max(std::max(least, p.draft_slots) * (int64_t) p.half, p.cache.full_bytes() - p.cache.elastic_bytes());
    return (uint64_t) std::max<int64_t>(mapped - kept - granule, 0) / granule * granule;
}

bool Experts::give_up(uint64_t bytes, int64_t least, core::vmm::Transfer& pages, std::string& err) {
    Impl& p = *impl_;
    if (bytes == 0 || !p.cache.valid()) return true;   // before place(): the driver still has it
    const int64_t keep = p.cache.shrink_limit(p.cache.mapped_bytes() - (int64_t) bytes), n = p.cache.slots_after_shrink(keep);
    if ((int64_t) bytes > p.cache.elastic_bytes() || n < std::max(least, p.draft_slots)) {
        err = "no VRAM for more context: the experts' copies are down to " + std::to_string(slots() / kParts);
        return false;
    }
    if (!settle(err)) return false;
    for (const Placement::Carry& c : p.where.resize(n))
        cudaMemcpyAsync(p.cache.device_slot(c.to), p.cache.device_slot(c.from), p.half, cudaMemcpyDeviceToDevice, p.copy);
    p.tab_old = true;
    if (cudaStreamSynchronize(p.copy) != cudaSuccess) {
        err = "moving the experts' copies failed";
        return false;
    }
    return p.cache.shrink(keep, err, &pages);
}

bool Experts::take_back(core::vmm::Transfer& pages, std::string& err) {
    Impl& p = *impl_;
    if (!p.cache.valid() || p.cache.mapped_bytes() >= p.cache.full_bytes() || pages.bytes() == 0) return true;
    const bool ok = p.cache.grow(p.cache.mapped_bytes() + (int64_t) pages.bytes(), err, &pages);
    p.where.resize(p.cache.slots());
    return ok;
}

bool Experts::set_low(bool low, int64_t least, std::string& err) {
    Impl& p = *impl_;
    if (!p.cache.valid()) return true;
    size_t free_b = 0, total_b = 0;
    const int64_t had = p.cache.mapped_bytes();
    if (low) {
        core::vmm::Transfer none(core::vmm::granularity(), 0);
        if (const uint64_t bytes = spare(least); bytes > 0 && !give_up(bytes, least, none, err)) return false;
        p.given += had - p.cache.mapped_bytes();
        cudaMemGetInfo(&free_b, &total_b);
        p.free_low = (int64_t) free_b;
        return true;
    }
    if (p.given == 0) return true;
    cudaMemGetInfo(&free_b, &total_b);
    const int64_t taken = std::max<int64_t>(p.free_low - (int64_t) free_b, 0);
    std::string why;
    if (taken < p.given) p.cache.grow(had + p.given - taken, why);
    p.given -= p.cache.mapped_bytes() - had;
    p.free_low = (int64_t) free_b - (p.cache.mapped_bytes() - had);
    if (p.given > 0)
        log::warn(kArea, "experts: %.2f GiB of VRAM did not come back, other programs hold it", (double) p.given / 1073741824.0);
    p.where.resize(p.cache.slots());
    for (;;) {
        std::vector<Placement::Move> m = p.where.fills(kFills);
        if (m.empty()) return true;
        p.start(std::move(m));
        if (!settle(err)) return false;
    }
}

uint8_t* Experts::lend(int64_t slots) {
    Impl& p = *impl_;
    if (slots <= 0) return nullptr;
    p.where.lend(slots);
    p.lent = p.tab_old = true;
    return p.cache.device_slot((int32_t) (this->slots() - slots));
}

bool Experts::restore(std::string& err) {
    Impl& p = *impl_;
    p.where.give_back();
    p.lent = false;
    if (p.moving()) return bring_in(), true;
    for (;;) {
        std::vector<Placement::Move> m = p.where.fills(kFills);
        if (m.empty()) return true;
        p.start(std::move(m));
        if (!settle(err)) return false;
    }
}

const uint8_t* Experts::copy(int layer, int e, int part) const {
    const Impl& p = *impl_;
    const int32_t slot = p.where.slot_of(layer, e * kParts + part);
    return slot < 0 ? nullptr : p.cache.device_slot(slot);
}

const uint8_t* Experts::host(int layer, int e) const { return impl_->blob(layer, e); }

const uint8_t* Experts::columns(int layer, int e) const { return impl_->columns(layer, e); }

bool Experts::has_cpu() const { return impl_->pool != nullptr; }

cpu::ExpertPool* Experts::pool() const { return impl_->pool.get(); }

const cpu::NativeFmt& Experts::format() const { return impl_->fmt; }

void Experts::start(int layer, const std::vector<Share>& shares, const int32_t* rows, int n_rows, const float* x, float* out) {
    Impl& p = *impl_;
    if (shares.empty()) return;
    if (n_rows > p.act_rows) {
        void* more = platform::alloc_aligned((size_t) n_rows * cpu::kNativeActBytes, 64);
        if (!more) throw std::runtime_error("no memory for the CPU experts' rows");
        platform::free_aligned(std::exchange(p.acts, static_cast<uint8_t*>(more)));
        p.act_rows = n_rows;
    }
    std::vector<uint8_t> quant((size_t) n_rows, 0);
    std::vector<cpu::ExpertJobMulti>& jobs = p.prompt_jobs;
    jobs.clear();
    for (const Share& s : shares)
        for (int i = 0; i < s.n; ++i) {
            if (i % cpu::MAXT == 0) jobs.push_back(p.job(layer, s.e));
            cpu::ExpertJobMulti& j = jobs.back();
            const int r = rows[s.first + i];
            uint8_t* act = p.acts + (size_t) r * cpu::kNativeActBytes;
            if (!std::exchange(quant[(size_t) r], (uint8_t) 1)) cpu::native_quant_act(p.fmt, x + (size_t) r * p.width, act);
            j.nact[j.nt] = act;
            j.out[j.nt++] = out + (size_t) (s.first + i) * p.width;
        }
    p.started = std::min((int) jobs.size(), cpu::ExpertPool::kMaxSplitMulti);
    p.pool->start_split_multi_native(p.fmt, jobs.data(), p.started, nullptr, true);
}

void Experts::finish() {
    Impl& p = *impl_;
    if (p.started == 0) return;
    p.pool->finish_split_multi_native();
    p.pool->run_split_multi_native(p.fmt, p.prompt_jobs.data() + p.started, (int) p.prompt_jobs.size() - p.started, true);
    p.started = 0;
}

void Experts::ring(int layer, int rows, const float* x, const int32_t* ids, void* stream) {
    Impl& p = *impl_;
    moe_ring(ids, rows, p.k, p.n_expert, table(layer), x, p.width, layer, p.x_m, p.ids_m, p.bell, p.seq, stream);
}

void Experts::hidden(const unsigned long long* down, const int32_t* start, const int32_t* n_groups, const int32_t* dst, const void* rows,
                     void* stream) {
    Impl& p = *impl_;
    moe_hidden(down, start, n_groups, dst, rows, (int) p.fmt.n_ff, p.hidden_m, p.bell, p.seq, p.seq + 16, stream);
}

void Experts::merge(int layer, int rows, const int32_t* ids, float* out, bool wait, void* stream) {
    Impl& p = *impl_;
    moe_merge(ids, rows, p.k, table(layer) + p.n_expert, p.out_m, out, p.width, p.bell, p.seq, wait, stream);
}

bool Experts::failed(std::string& err) const {
    std::lock_guard<std::mutex> lk(impl_->err_mu);
    if (impl_->error.empty()) return false;
    err = impl_->error;
    return true;
}

int64_t Experts::cpu_pairs() const { return impl_->pairs_done.load(std::memory_order_relaxed); }

}  // namespace qwada::models::mistral5
