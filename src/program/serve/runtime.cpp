// src/program/serve/runtime.cpp - lifecycle of the persistent engine.
#include "state.hpp"

namespace qwada::program::serve {

// The dashboard subscribes once. Sample the in-memory indexes between requests,
// without waiting for disk I/O or adding commands to the inference queue.
void Runtime::report_cache() {
    if (!cache_watch || !conversations) return;
    qwada::core::ConversationStore::Inventory d;
    cache_pending = disk.enabled() && !disk.try_inventory(d);
    if (cache_pending) return;
    cache_pending = d.queued != 0;
    const auto& ram = *conversations;
    char line[640];
    std::snprintf(line, sizeof line,
                  "CACHE ram_count=%zu ram_tokens=%zu ram_bytes=%zu ram_retained=%zu ram_evictions=%zu "
                  "slot_count=%zu slot_bytes=%zu ram_slots=%d ram_mib=%lld dynamic=%d "
                  "disk_count=%llu disk_tokens=%llu disk_bytes=%llu disk_used=%llu disk_mib=%lld "
                  "disk_queued=%llu disk_evictions=%llu",
                  ram.size(), ram.parked_tokens(), ram.bytes(), ram.retained_bytes(), ram.evictions(),
                  ram.slot_size(), ram.slot_bytes(), ram.enabled() ? o.conversation_cache_slots : 0,
                  ram.enabled() ? (long long) o.conversation_cache_mib : 0LL, (int) o.conversation_cache_dynamic,
                  (unsigned long long) d.count, (unsigned long long) d.tokens, (unsigned long long) d.bytes,
                  (unsigned long long) d.budget_used, disk.enabled() ? (long long) o.conversation_cache_disk_mib : 0LL,
                  (unsigned long long) d.queued, (unsigned long long) d.evictions);
    if (last_cache_report == line) return;
    last_cache_report = line;
    std::puts(line);
    std::fflush(stdout);
}

void Runtime::start_guard() {
    qwada::platform::stop_memory_watchdog();
    guard_floor = qwada::platform::ram_reserve();
    if (guard_floor > 0) qwada::platform::start_ram_guard(guard_floor);
    disk_floor = guard_floor + (1ull << 30);
    // what a stop's error compares against, to tell the engine's own growth from other programs'
    ready_avail = qwada::platform::available_memory();
    ready_rss = (uint64_t) qwada::platform::process_memory().rss_mib << 20;
    shed_drop = 0;
}

uint64_t Runtime::conversation_floor() const {
    const uint64_t policy = disk.enabled() ? disk_floor : (o.conversation_cache_dynamic ? guard_floor : 0);
    return std::max<uint64_t>(policy, (uint64_t) o.conversation_cache_min_free_mib << 20);
}

// An eviction already owns all its bytes. Serialize an oversized handoff
// instead of retaining another queued image or allocating a second copy.
bool Runtime::spill_parked(qwada::core::SavedConversation&& image) {
    if (!disk.enabled() || disk_has(image.live.ids, image.live.imgs, image.checkpoints, image.cvec)) return false;
    auto prefix = image.disk_prefix;
    const uint64_t bytes = image.bytes();
    if (!o.conversation_cache_dynamic || bytes <= kDiskQueueCap)
        return disk.put(std::move(image), kDiskQueueCap, nullptr, &prefix);
    if (!capture_admit(0, disk_floor) || bytes > ((uint64_t) o.conversation_cache_disk_mib << 20)) return false;
    disk.flush();
    const bool queued = disk.put(std::move(image), bytes, nullptr, &prefix);
    disk.flush();
    return queued;
}

void Runtime::trim_conversations() {
    if (!o.conversation_cache_dynamic || !conversations || !conversations->bytes()) return;
    const auto avail = qwada::core::conversation_available_memory();
    if (!avail) return;
    const uint64_t floor = conversation_floor();
    if (*avail >= floor) return;
    ckd_finish();
    const size_t freed = conversations->trim_to_floor(*avail, floor);
    if (!freed) return;
    // Above the guard, hand owned images to the writer without copying them.
    // Below it, release RAM immediately, even when no disk copy exists.
    for (auto& image : conversations->take_spilled())
        if (capture_admit(0, disk_floor)) spill_parked(std::move(image));
    qwada::core::CheckpointBytes::allocator_type::release_pooled();
    qwada::log::info("qwada serve", "conversation cache: trimmed %zu MiB (%llu MiB available, %llu MiB floor)",
                     freed >> 20, (unsigned long long) (*avail >> 20), (unsigned long long) (floor >> 20));
}

void Runtime::shed_if_low() {
    if (qwada::platform::ram_guard_level() == qwada::platform::RamLevel::Ok) return;
    const uint64_t drop = qwada::platform::ram_guard_drops();
    if (drop == shed_drop) return;
    shed_drop = drop;
    if (conversations) {
        ckd_finish();
        const size_t parked = conversations->size();
        const size_t freed = conversations->clear();
        size_t to_disk = 0;
        for (auto& sc : conversations->take_spilled())
            if (disk.enabled() && !disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.cvec) &&
                disk.put(std::move(sc), kDiskQueueCap))
                ++to_disk;
        if (freed > 0)
            qwada::log::info("qwada serve", "RAM guard: %zu parked conversations (%zu MiB) leave RAM, %zu of them "
                              "to disk", parked, freed >> 20, to_disk);
    }
    if (const size_t pooled = qwada::core::CheckpointBytes::allocator_type::release_pooled(); pooled > 0)
        qwada::log::info("qwada serve", "RAM guard: freed %zu MiB of checkpoint blocks kept for reuse",
                          pooled >> 20);
    const uint64_t before = qwada::platform::available_memory();
    qwada::platform::release_free_heap();
    const uint64_t after = qwada::platform::available_memory();
    qwada::log::info("qwada serve", "RAM guard: free heap returned to the OS, %lld MiB free now (%+lld MiB)",
                      (long long) (after >> 20), ((long long) after - (long long) before) / (1ll << 20));
}

int Runtime::execute() {
    if (const int code = init_before_input()) return code;
    if (const int code = init_protocol()) return code;
    if (const int code = announce()) return code;
    if (const int code = init_after_input()) return code;
    report_card_free();
    watch_vram();
    return run_requests();
}

std::string Runtime::tune_words() const {
    size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess) return {};
    long long dedicated = -1, shared = -1;
    std::vector<qwada::platform::GpuProcess> processes;
    if (qwada::platform::gpu_processes(qwada::core::device_luid(0), processes, false))
        for (const auto& p : processes)
            if (p.pid == qwada::platform::process_id()) {
                dedicated = (long long) (p.dedicated >> 20);
                shared = (long long) (p.shared >> 20);
            }
    return "free_mib=" + std::to_string(free >> 20) + " reserve=" + std::to_string(o.vram_reserve_mib) +
           " dedicated=" + std::to_string(dedicated) + " shared=" + std::to_string(shared);
}

// The engine's own memory on the card, every few seconds from here on. A driver that pages device memory moves part of
// it to system RAM when another program needs room on the card: the card's share drops and the system memory's grows
// by as much, and every request after runs slower. A move that goes on over several looks is reported once it stops,
// with the program that grew most meanwhile (named while it still runs).
void Runtime::watch_vram() const {
    namespace bp = qwada::platform;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    const uint64_t luid = qwada::core::device_luid(dev);
    std::vector<bp::GpuProcess> first;
    if (!bp::gpu_processes(luid, first, false)) return;   // the OS keeps no such counters
    std::thread([luid, first] {
        const int64_t self = bp::process_id();
        std::vector<bp::GpuProcess> last = first, now, start;
        auto held = [](const std::vector<bp::GpuProcess>& ps, int64_t pid) {
            for (const bp::GpuProcess& p : ps)
                if (p.pid == pid) return p;
            return bp::GpuProcess{};
        };
        int64_t moved = 0, grew = 0;
        std::string who;
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(5));
            if (!bp::gpu_processes(luid, now, false)) continue;
            const bp::GpuProcess a = held(last, self), b = held(now, self);
            const int64_t drop = (int64_t) a.dedicated - (int64_t) b.dedicated;
            const int64_t rise = (int64_t) b.shared - (int64_t) a.shared;
            if (a.pid != 0 && b.pid != 0 && drop >= ((int64_t) kMovedMib << 20) && rise >= drop / 2) {
                if (moved == 0) start = last;
                moved += std::min(drop, rise);
                for (const bp::GpuProcess& p : now) {
                    const int64_t g = (int64_t) p.dedicated - (int64_t) held(start, p.pid).dedicated;
                    if (p.pid == self || g <= grew) continue;
                    grew = g;
                    who = "pid " + std::to_string((long long) p.pid);
                    std::vector<bp::GpuProcess> named;
                    if (bp::gpu_processes(luid, named, true) && !held(named, p.pid).name.empty())
                        who = held(named, p.pid).name;
                }
            } else if (moved > 0) {
                const std::string by = who.empty() ? std::string()
                                                   : ", " + who + " took " + std::to_string((long long) (grew >> 20)) +
                                                         " MiB on the card";
                qwada::log::warn("qwada serve", "the driver moved %lld MiB of engine memory to system RAM%s; requests "
                                  "run slower until the engine restarts", (long long) (moved >> 20), by.c_str());
                moved = grew = 0;
                who.clear();
            }
            last.swap(now);
        }
    }).detach();
}

int Runtime::run_requests() {
    for (;;) {
        const Flow flow = dispatch();
        if (flow == Flow::error) {
            if (qwada::core::gpu_left_running().load()) {   // the teardown would wait for the stuck window forever
                qwada::log::error("qwada serve", "the GPU did not finish a released window: ending without the CUDA teardown");
                std::fflush(stdout);
                qwada::platform::cuda_release();   // no atexit on this exit
                std::_Exit(1);
            }
            return 1;
        }
        if (flow == Flow::quit) return shutdown();
    }
}

// Whether the disk tier needs no new copy of a conversation: it is short (below the disk's minimum, or below
// --conversation-cache-min-tokens when that is higher), or a stored prefix of it reaches within
// kDiskStaleTokens of the chain's deepest checkpoint (the point its next turn goes on from; a restore
// from that copy reads the rest again).  Each turn of a growing conversation is not written again in full.
bool Runtime::disk_has(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, bool cvec) {
    if (o.conversation_cache_dynamic && disk.holds(ids, imgs, cvec)) return true;
    if ((int64_t) ids.size() < std::max<int64_t>(disk_min_tokens(), o.conversation_cache_min_tokens)) return true;
    int64_t deepest = 0;
    for (const ConvCheckpoint& c : cks) deepest = std::max<int64_t>(deepest, (int64_t) c.ids.size());
    if (deepest <= 0) deepest = (int64_t) ids.size();
    const auto m = disk.best(ids.data(), ids.size(), imgs, cvec);
    return m.tokens > 0 && m.tokens + kDiskStaleTokens >= deepest;
}

int Runtime::shutdown() {
    // the conversations this process holds go to the disk tier before it ends
    if (disk.enabled()) {
        const auto t0 = Clock::now();
        const size_t written = spill_to_disk(true, SIZE_MAX);
        const auto st = disk.stats();
        qwada::log::info("qwada serve", "conversation cache: %zu conversations written to disk at exit in %.0f ms; "
                          "on disk %zu (%.2f GiB); since the start written %zu (%.2f GiB, %.2f GiB with the shared "
                          "files they reuse), read back %zu (%.2f GiB), evicted %zu, dropped %zu", written,
                          std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), st.files,
                          (double) st.bytes / 1073741824.0, st.written, (double) st.written_bytes / 1073741824.0,
                          (double) st.whole_bytes / 1073741824.0, st.restored, (double) st.read_bytes / 1073741824.0,
                          st.evicted, st.dropped);
    }
    at_exit();
    return 0;
}

}  // namespace qwada::program::serve
