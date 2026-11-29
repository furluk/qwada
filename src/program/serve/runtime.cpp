// src/program/serve/runtime.cpp - lifecycle of the persistent engine.
#include "state.hpp"

namespace basalt::program::serve {

void Runtime::start_guard() {
    basalt::platform::stop_memory_watchdog();
    guard_floor = basalt::platform::ram_reserve();
    if (guard_floor > 0) basalt::platform::start_ram_guard(guard_floor);
    disk_floor = guard_floor + (1ull << 30);
    // what a stop's error compares against, to tell the engine's own growth from other programs'
    ready_avail = basalt::platform::available_memory();
    ready_rss = (uint64_t) basalt::platform::process_memory().rss_mib << 20;
    shed_drop = 0;
}

void Runtime::shed_if_low() {
    if (basalt::platform::ram_guard_level() == basalt::platform::RamLevel::Ok) return;
    const uint64_t drop = basalt::platform::ram_guard_drops();
    if (drop == shed_drop) return;
    shed_drop = drop;
    if (conversations) {
        const size_t parked = conversations->size();
        const size_t freed = conversations->clear();
        size_t to_disk = 0;
        for (auto& sc : conversations->take_spilled())
            if (disk.enabled() && !disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.cvec) &&
                disk.put(std::move(sc), kDiskQueueCap))
                ++to_disk;
        if (freed > 0)
            basalt::log::info("basalt serve", "RAM guard: %zu parked conversations (%zu MiB) leave RAM, %zu of them "
                              "to disk", parked, freed >> 20, to_disk);
    }
    if (const size_t pooled = basalt::core::CheckpointBytes::allocator_type::release_pooled(); pooled > 0)
        basalt::log::info("basalt serve", "RAM guard: freed %zu MiB of checkpoint blocks kept for reuse",
                          pooled >> 20);
    const uint64_t before = basalt::platform::available_memory();
    basalt::platform::release_free_heap();
    const uint64_t after = basalt::platform::available_memory();
    basalt::log::info("basalt serve", "RAM guard: free heap returned to the OS, %lld MiB free now (%+lld MiB)",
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

// The engine's own memory on the card, every few seconds from here on. A driver that pages device memory moves part of
// it to system RAM when another program needs room on the card: the card's share drops and the system memory's grows
// by as much, and every request after runs slower. A move that goes on over several looks is reported once it stops,
// with the program that grew most meanwhile (named while it still runs).
void Runtime::watch_vram() const {
    namespace bp = basalt::platform;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    const uint64_t luid = basalt::core::device_luid(dev);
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
                basalt::log::warn("basalt serve", "the driver moved %lld MiB of engine memory to system RAM%s; requests "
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
            if (basalt::core::gpu_left_running().load()) {   // the teardown would wait for the stuck window forever
                basalt::log::error("basalt serve", "the GPU did not finish a released window: ending without the CUDA teardown");
                std::fflush(stdout);
                basalt::platform::cuda_release();   // no atexit on this exit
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
        basalt::log::info("basalt serve", "conversation cache: %zu conversations written to disk at exit in %.0f ms; "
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

}  // namespace basalt::program::serve
