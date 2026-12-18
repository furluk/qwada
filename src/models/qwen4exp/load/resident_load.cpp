#include "qwada/models/qwen4exp/shared_names.hpp"
#include "context.hpp"

namespace qwada::models::qwen4exp::generate {

int resident_load(Context& context) {
    auto& o = *context.o;
    auto& err = *context.err;
    auto& g = *context.g;
    auto& profile = *context.profile;
    auto& expert_total_bytes = *context.expert_total_bytes;
    auto& ss = *context.ss;
    auto& stages = *context.stages;
    auto& profile_all = *context.profile_all;
    auto& src = *context.src;
    auto& srcp = *context.srcp;
    auto& auto_resident_bytes = *context.auto_resident_bytes;
    auto& xcache = *context.xcache;
    auto& cache_fill_bytes = *context.cache_fill_bytes;
    auto& peer = *context.peer;
    auto& measure_pinned_share = context.measure_pinned_share;
    auto& lend_pct_for_share = context.lend_pct_for_share;
    auto& auto_lend_pct = *context.auto_lend_pct;
    auto& kMaxAutoChunk = *context.kMaxAutoChunk;
    auto& auto_ceiling = *context.auto_ceiling;
    auto& adapt_fast_on = *context.adapt_fast_on;
    auto& lend_from = *context.lend_from;
    auto& stage_held = *context.stage_held;
    auto& peer_only = *context.peer_only;
    auto& peer_only_bytes = *context.peer_only_bytes;

    // ---- the resident RAM mode (--resident-experts / --resident-cpu-experts): the experts the GPU cache does not
    // hold are copied from the experts section into RAM once, so no decode or prompt step reads the file (the plain mmap
    // mode reads them through the OS file cache, which a small-RAM PC keeps giving back to the SSD).  Built here,
    // after the prompt path's lend plan is known: the slots it may lend (the cache's last ones) have their experts
    // streamed during a prompt and copied back after it, so those are kept in RAM too as far as RAM allows.  The
    // bytes are the file's bytes and the placement is the same, so the answers are the plain mmap mode's; the
    // share-of-pinned figure above (which sizes the prompt path) is left as the mmap mode's for the same reason.
    if (o.resident_cpu_experts) {
        // the RAM copy is sized from the available RAM: without a reading the experts would silently stay in the file
        if (qwada::core::detail::HostMemory hm; !qwada::core::detail::host_available_memory(hm))
            return fatal_start_error(
                "cannot determine the available RAM (no MemAvailable in /proc/meminfo, or a malformed cgroup memory "
                "limit or memory.stat), which the resident RAM mode (--resident-experts) sizes its copy of the "
                "experts from");
        // the copy leaves the reserve free (or the legacy headroom, when larger), and the driver's tracking of the
        // buffers whose RAM is held for them
        const uint64_t reserve = qwada::platform::ram_reserve();
        const uint64_t floor = o.serve && o.conversation_cache_dynamic
            ? std::max<uint64_t>(reserve, (uint64_t) o.conversation_cache_min_free_mib << 20) : reserve;
        uint64_t resident_headroom =
            std::max(o.resident_headroom, floor) + qwada::core::pin_tracking_bytes(qwada::core::host_plan_bytes());
        src.set_file_cache(*context.file_cache);
        bool mirrored = false;
        if (o.expert_mirror != ExpertMirror::compact) {
            // The prompt and checkpoint buffers are already held. Conversation snapshots grow on demand.
            const uint64_t conversations = o.serve && !o.conversation_cache_dynamic && o.conversation_cache_mib > 0
                ? (uint64_t) o.conversation_cache_mib << 20 : 0;
            std::string why;
            if (!stages.empty() || o.peer_exclusive || srcp != &src)
                why = "incompatible expert placement";
            else if (o.resident_budget && o.resident_budget < expert_total_bytes)
                why = "all experts exceed --resident-budget-gib";
            else
                mirrored = src.pin_cache_complement(xcache, why, true, {}, 0, resident_headroom + conversations,
                                                    0, nullptr, true);
            if (!mirrored) {
                if (o.expert_mirror == ExpertMirror::full)
                    return fatal_start_error("--expert-mirror full: " + why);
                qwada::log::info("qwada generate", "expert mirror: compact (%s)", why.c_str());
            } else {
                qwada::log::info("qwada generate", "expert mirror: full, %lld experts, %.2f GiB pinned",
                                 (long long) (g.n_layers * g.n_expert), (double) src.pinned_bytes() / 1073741824.0);
            }
        }
        // A full mirror never has to copy a GPU eviction back into a spare RAM slot.
        if (!mirrored && adapt_fast_on)
            src.set_spares(o.peer_exclusive ? o.adapt_swaps * kSatBoost + std::max(o.peer_adapt_swaps, o.adapt_swaps)
                                            : o.adapt_swaps * kSatBoost);
        if (!mirrored && o.adapt_every > 0 && o.adapt_swaps > 0 && !adapt_fast_on &&
            !src.reserve_exchanges(std::min<int64_t>(o.adapt_swaps, 96), err)) {
            qwada::log::error("qwada", "CPU expert residency: %s", err.c_str());
            return 1;
        }
        // The experts no GPU tier holds, and the RAM there is for them: when the copy cannot hold them all, the rest
        // are read from the file through the OS file cache, which keeps its floor free beside the reserve.  Every
        // host buffer the engine takes later is allocated or held by now, so the copy takes what is above that, less
        // the driver's tracking of its own pages.
        if (!mirrored) {
            const uint64_t gpu_held = std::min(expert_total_bytes, cache_fill_bytes + peer_only_bytes);
            const uint64_t complement = expert_total_bytes - gpu_held;
            qwada::core::detail::HostMemory hm;
            const uint64_t avail = qwada::core::detail::host_available_memory(hm) ? hm.available : 0;
            const uint64_t cache_keep =
                qwada::core::file_cache_keep(avail, resident_headroom, o.resident_pin, complement, *context.file_cache);
            resident_headroom += cache_keep;
            const uint64_t room = qwada::core::ram_tier_room(avail, resident_headroom, o.resident_pin);
            const uint64_t copy =
                std::min({o.resident_budget > 0 ? o.resident_budget : auto_resident_bytes, complement, room});
            const uint64_t file_bytes = complement - copy;
            if (avail > 0 && file_bytes > 0) {
                constexpr double kGiB = 1073741824.0;
                if (o.resident_budget > 0 && o.resident_budget > room) {
                    return fatal_start_error(
                        "--resident-budget-gib " + gib_text(o.resident_budget) + " too high: " + gib_text(avail) +
                        " GiB free, " + gib_text(resident_headroom) + " GiB reserve, file cache and the driver's page "
                        "tracking; max " +
                        gib_text(room));
                }
                qwada::log::info("qwada generate", "RAM floor %.1f GiB (%.1f file cache) of %.1f GiB free, %.1f GiB "
                                     "experts on SSD, RAM copy <= %.1f GiB", (double) (avail - room) / kGiB,
                                  (double) cache_keep / kGiB, (double) avail / kGiB, (double) file_bytes / kGiB,
                                  (double) (o.resident_budget > 0 ? std::min(o.resident_budget, room) : room) / kGiB);
            }
        }
        std::vector<std::pair<int32_t, int32_t>> gpu_only = peer_only;
        gpu_only.insert(gpu_only.end(), stage_held.begin(), stage_held.end());
        const auto& rank = stages.empty() ? profile : profile_all;
        bool resident_ok = mirrored ||
            src.pin_cache_complement(xcache, err, o.resident_pin, gpu_only, lend_from, resident_headroom,
                                     o.resident_budget, &rank);
        std::string whole_err;
        if (!resident_ok && o.resident_soft) {
            // the whole complement does not fit - keep what does, the hottest by the profile, through the budget
            // path (sized by the RAM alone) instead of none: the misses outside it read the same file bytes the mmap
            // fallback reads, so the answers are unchanged.  Nothing pinned: the fallback below.
            whole_err = err;
            resident_ok = src.pin_cache_complement(xcache, err, o.resident_pin, gpu_only, -1, resident_headroom,
                                                   qwada::core::FileExpertSource::kResidentWhatFits, &rank);
            if (resident_ok) {
                qwada::log::warn("qwada generate", "the whole complement does not fit in RAM (%s); the hottest %.2f GiB "
                                     "are kept in RAM", whole_err.c_str(), (double) src.resident_bytes() / 1073741824.0);
            }
            else
                err = whole_err + "; " + err;
        }
        if (resident_ok && o.prefill_auto_fit && lend_from >= 0) {
            // A lent slot whose expert the complement holds is refilled from RAM; the others are read from the file.
            // Allow the backed slots plus a fixed amount of file reading per prompt.  Those reads are evictable page
            // cache that the refill passes through once, so two chunks' worth are funded; the read-time cap
            // (kMaxAutoChunk) bounds the chunk, so the ceiling stops there too.
            const int64_t allow = src.resident_lent_slots() +
                                  (int64_t) (2 * qwada::platform::kPromptFileReadBytes / std::max<uint64_t>(1, qwada::kernels::cpu::expert_layout().max_blob));
            auto_ceiling = std::max<int64_t>(8192, engine_local::biggest_chunk(std::min<int64_t>(auto_ceiling, kMaxAutoChunk),
                                                                 [&](int64_t t) { return serve_loans::lend_slots(xcache, g, ss, t) <= allow; }));
        }
        if (resident_ok) {
            if (o.serve) qwada::platform::watch_resident_ram(true, src.resident_bytes());
            qwada::log::info("qwada generate", "resident RAM mode: %.2f GiB of experts in RAM (%s), %lld in the GPU "
                                 "cache; adaptive swaps %s",
                         (double) src.resident_bytes() / 1073741824.0,
                         src.complement_pinned() ? "page-locked" : src.locked_bytes() > 0 ? "locked" : "pageable",
                         (long long) xcache.resident(),
                         o.adapt_every <= 0 || o.adapt_swaps <= 0 ? "off" :
                         mirrored ? "load from the pinned mirror" : "exchange them with the GPU cache (no file reads)");
            measure_pinned_share();   // the loans sized from here on see the pinned complement
            auto_lend_pct = lend_pct_for_share();
            if (o.prefill_auto)
                qwada::log::info("qwada generate", "prompt path lends at most %lld%% of the cache (%.0f%% of the expert "
                                     "bytes pinned)", (long long) auto_lend_pct,
                             100.0 * qwada::prefill::Prefill::pinned_share());
        } else if (o.resident_soft) {
            qwada::log::warn("qwada generate", "the resident RAM mode does not fit (%s)", err.c_str());
        } else if (o.resident_budget > 0) {
            // a RAM budget that cannot be kept is not a reason to stop - the experts it would have held are read from
            // the files like the ones outside it (pin_cache_complement leaves nothing half-built)
            qwada::log::warn("qwada generate", "the RAM budget (--resident-budget-gib) cannot be kept (%s)",
                         err.c_str());
        } else {
            qwada::log::error("qwada generate", "CPU expert residency: %s", err.c_str());
            return 1;
        }
    }
    // experts no RAM tier holds (none was asked for, or the RAM is short) are read from the file when needed
    if (srcp == &src && !src.complement_ready() && expert_total_bytes > cache_fill_bytes) {
        qwada::core::LoadProgress::skipped(expert_total_bytes - cache_fill_bytes - peer_only_bytes);
        qwada::core::LoadProgress::plan("ram", 0);
    }
    // the peer's swaps keep their experts in RAM or on a GPU, never only in the file
    if (o.peer_exclusive && peer.valid() && srcp == &src && src.complement_ready()) peer.set_exclusive(&src);
    return prompt_split(context);
}

}
