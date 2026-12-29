// src/models/qwen4exp/serve/qfn_commands.cpp - the protocol commands that reach Flash-Next's tiers.
#include "models/qwen4exp/adapter.hpp"
#include "qwada/models/qwen4exp/shared_names.hpp"
#include "qwada/platform/gpu.hpp"
#include "qfn_request.hpp"
#include "../prefill/hybrid.hpp"
#include "../../../program/tokenizer/unicode_flags.hpp"
#include "../../../program/cli/tokens.hpp"

namespace qwada::models::qwen4exp::serve {

bool QfnRuntime::windows_in_flight() { return piped && pipe_inflight(); }
bool QfnRuntime::next_batch_window() { return piped ? pump(true) : batch_step(); }
// a request reads its prompt through every stage: the groups in flight finish first
bool QfnRuntime::drain_windows() { return !piped || pipe_drain(); }

void QfnRuntime::script_command(const std::string& line) {
    char* e1 = nullptr;
    const long b = std::strtol(line.c_str() + 8, &e1, 10);
    char* e2 = nullptr;
    const unsigned long long seed = std::strtoull(e1, &e2, 10);
    std::vector<int64_t> sids;
    std::string se;
    if (b < 0 || b >= (long) bs.size() || e2 == e1 || !cli::parse_i64_list(e2, sids, se)) {
        std::printf("ERR BSCRIPT: bad slot or list\n");
        std::fflush(stdout);
        return;
    }
    bscript[(size_t) b].first.assign(sids.begin(), sids.end());
    bscript[(size_t) b].second = seed;
}

void QfnRuntime::probe_command(const std::string& line, std::string& perr) {
    if (line == "PROBE tune") {
        size_t free = 0, total = 0;
        if (cudaMemGetInfo(&free, &total) != cudaSuccess) { perr = "PROBE: VRAM query failed"; return; }
        long long dedicated = -1, shared = -1;
        std::vector<platform::GpuProcess> processes;
        if (platform::gpu_processes(core::device_luid(0), processes, false)) {
            for (const auto& p : processes) if (p.pid == platform::process_id()) {
                dedicated = (long long) (p.dedicated >> 20);
                shared = (long long) (p.shared >> 20);
            }
        }
        const char* mode = dflash2 ? (dflash2->uses_mtp() ? "dmtp" : "dflash2") : mtp_on ? "mtp" : "plain";
        std::printf("PROBE end mode=%s scale=%.9g prob=%.9g hybrid_max=%lld hybrid_rows=%lld "
                    "adaptive=%d slots=%lld free_mib=%zu reserve=%d workers=%d share=%.9g "
                    "misses=%d windows=%lld every=%d swaps=%d decay=%.9g dedicated=%lld shared=%lld\n",
                    mode, (double) core::draft_cum_user_scale(), (double) dmtp_min_prob,
                    (long long) qwada::prefill::hybrid_limit(), (long long) hybrid_rows,
                    (int) (!drive.d.usage.empty() && adapt_fast && !host_res.empty()),
                    (long long) xcache.slots(), free >> 20, o.vram_reserve_mib, pool.active_workers(), o.prefill_cpu_share,
                    (int) experts_out(), (long long) probe_windows, o.adapt_every, o.adapt_swaps, (double) fast_decay,
                    dedicated, shared);
    } else if (line.rfind("PROBE set ", 0) == 0) {
        {
            if (ba_job) { ba_thr.join(); ba_job = false; }
            std::istringstream kvs(line.substr(10));
            for (std::string kv; kvs >> kv;) {
                const size_t eq = kv.find('=');
                const std::string key = eq == std::string::npos ? kv : kv.substr(0, eq);
                char* end = nullptr;
                const char* value = eq == std::string::npos ? "" : kv.c_str() + eq + 1;
                const double v = std::strtod(value, &end);
                if (end == value || *end || !std::isfinite(v)) { perr = "PROBE: bad setting " + kv; break; }
                if (key == "workers" && v >= 1 && v <= INT32_MAX) pool.set_active_workers((int) v);
                else if (key == "share" && v >= 0 && v <= 1) sp.set_cpu_share(v);
                else if (key == "draft" && v >= 0) qwada::core::draft_cum_user_scale() = (float) v;
                else if (key == "hybrid" && (v == 0 || (v >= 6144 && v <= qwada::prefill::hybrid_limit())))
                    probe_hybrid = (int64_t) v;
                else if (key == "dmtp" && dflash2 && dflash2->uses_mtp() && v >= 0 && v <= 1)
                    dmtp_min_prob = (float) v;
                else perr = "PROBE: bad setting " + kv;
            }
            if (perr.empty()) std::printf("PROBE end workers=%d\n", pool.active_workers());
        }
    } else if (line == "PROBE adapt" || line.rfind("PROBE adapt ", 0) == 0) {
        {
            if (ba_job) { ba_thr.join(); ba_job = false; }
            (void) probe_adapt(line, perr);
        }
    } else if (line != "PROBE rates") perr = "PROBE: expected PROBE rates, PROBE set or PROBE adapt";
    else {
        if (ba_job) { ba_thr.join(); ba_job = false; }
        qwada::program::ProbeEnv penv;
        penv.pool = &pool;
        penv.ram_blob = [this](int64_t l, int64_t e) { return srcp->resident_blob(l, e); };
        if (const qwada::kernels::cpu::ExpertLayout& lay = qwada::kernels::cpu::expert_layout(); lay.native) penv.fmt = lay.fmt;
        penv.peer_device = peer.valid() ? peer.device() : -1;
        penv.peer_path = qwada::models::qwen4exp::make_probe_peer_path();
        penv.n_layers = g.n_layers;
        penv.n_expert = g.n_expert;
        qwada::program::probe_rates(penv, stdout, perr);
    }
}

void QfnRuntime::sleep_command(Sleep to, std::string& verr) {
    const bool down = to != Sleep::awake;
    // A peer card's tier goes too.  Before a process checkpoint SLEEP then drops the RAM copy's
    // registration with the driver (the restore would map the copy into every context again); WAKE registers it again while
    // both caches refill from the ranges already back.  A tier or a registration that cannot come back
    // fails WAKE: the server then starts the engine again.
    std::string perr, reply, uerr;
    const auto tp = Clock::now();
    const bool repin = !down && src.complement_unpinned();
    std::function<bool(const void*, uint64_t)> ready;
    if (repin) {
        src.repin_start(4);
        ready = [this](const void* p, uint64_t n) { return src.repin_wait(p, n); };
    }
    const bool peer_ok = !peer.valid() || (down ? peer.sleep(perr) : peer.wake(perr, ready));
    vram_command(down ? "VRAM " + std::to_string(1ll << 30) : std::string("VRAM"), verr, true, &reply);
    if (repin) {
        if (!src.repin_finish(uerr) && verr.empty()) verr = "WAKE: " + uerr;
        qwada::log::info("qwada serve", "WAKE: the RAM copy registered again beside the caches' refill "
                          "in %.0f ms", std::chrono::duration<double, std::milli>(Clock::now() - tp).count());
    }
    if (to == Sleep::suspended && verr.empty() && src.complement_ready()) {
        const auto tu = Clock::now();
        if (src.unpin_complement(uerr))
            qwada::log::info("qwada serve", "SLEEP: the RAM copy's registration dropped in %.0f ms",
                              std::chrono::duration<double, std::milli>(Clock::now() - tu).count());
        else
            qwada::log::info("qwada serve", "SLEEP: the RAM copy stays registered (%s)", uerr.c_str());
    }
    if (!down && peer.valid() && peer_ok && !peer.wake_wait(perr)) {
        if (verr.empty()) verr = "WAKE: the peer card's tier could not come back (" + perr + ")";
    } else if (!down && !peer_ok) {
        if (verr.empty()) verr = "WAKE: the peer card's tier could not come back (" + perr + ")";
    } else if (!peer_ok) {
        qwada::log::warn("qwada serve", "SLEEP: the peer tier stays as it is (%s)", perr.c_str());
    } else if (peer.valid()) {
        qwada::log::info("qwada serve", "%s: the peer tier %s; %.0f ms with the main cache",
                          line.c_str(), down ? "gave its VRAM back" : "is back",
                          std::chrono::duration<double, std::milli>(Clock::now() - tp).count());
    }
    if (verr.empty()) std::fputs(reply.c_str(), stdout);
}

void QfnRuntime::between_requests(const std::string& line) {
    // every --expert-profile-save-every minutes, before the next request (at QUIT: after the loop)
    if (!heat.empty() && line != "QUIT" && o.expert_profile_save_min > 0 &&
        Clock::now() - profile_saved_at >= std::chrono::duration<double>(o.expert_profile_save_min * 60.0))
        save_profile("periodic");
    if (ba_job) { ba_thr.join(); ba_job = false; }   // (a request runs the same copy steps itself)
}

void QfnRuntime::after_input_start() { sp.should_stop = [&] { return halted(); }; }

void QfnRuntime::print_info() {
    // what the server's Monitor tab shows (the server skips unknown lines until READY)
    {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        // "Experts in VRAM" is every stage's cache, not one card's.  The caches hold disjoint pairs, so they add.
        const int64_t slots_primary = (int64_t) xcache.slots();
        const int64_t mib_primary = (int64_t) (xcache.bytes() >> 20);
        int64_t slots_all = slots_primary, mib_all = mib_primary;
        for (const auto& st : stages) {
            slots_all += (int64_t) st->cache.slots();
            mib_all += (int64_t) (st->cache.bytes() >> 20);
        }
        // the pack's quantization label (the last word of its name, without the publisher's prefixes) and the PCI
        // bus ids of the cards this engine computes on, primary first: what a benchmark row records
        std::string quant_label, gpu_ids;
        {
            const qwada::core::Json* nm = model_file.meta().get("name");
            quant_label = qwada::program::pack_quant_label(nm != nullptr && nm->is_string() ? nm->s : std::string());
            for (int d : qwada::program::engine_gpu_order(o.peer_device, o.peer_devices,
                                                           multi_gpu ? split_devs : std::vector<int>())) {
                char bus[32] = {};
                if (cudaDeviceGetPCIBusId(bus, sizeof bus, d) == cudaSuccess)
                    gpu_ids += (gpu_ids.empty() ? "" : ",") + std::string(bus);
            }
        }
        std::printf("INFO logit_bias=%lld context=%lld kv=%s kv_resident=%lld expert_slots=%lld expert_cache_mib=%lld "
                    "expert_slots_primary=%lld expert_cache_primary_mib=%lld spec=%d "
                    "mtp_max=%d lookup=%d vram_free_mib=%lld cvec=%s arena_mib=%lld pool_workers=%d pcie_frac=%.2f "
                    "conversation_cache_mib=%lld conversation_cache_slots=%d "
                    "conversation_cache_min_free_mib=%lld conversation_cache_min_tokens=%d turn_token=%lld tail_role_token=%lld vram_elastic=%d%s quant=%s gpus=%s engine=" QWADA_VERSION "\n",
                    (long long) n_vocab, (long long) o.max_context, o.kv.c_str(),
                    (long long) (g.n_qsa_layers() > 0 && ss.qsa_states[ss.qsa_primary()].kv_mode == 1
                                     ? ss.qsa_states[ss.qsa_primary()].n_slots * 4 : 0),
                    (long long) slots_all, (long long) mib_all,
                    (long long) slots_primary, (long long) mib_primary,
                    o.spec, o.mtp_max_t,
                    o.suffix_draft, (long long) (free_b >> 20), cvec_summary.c_str(),
                    (long long) ((o.mmap_experts ? src.resident_bytes() : qwada::kernels::cpu::expert_layout().total) >> 20),
                    pool.workers(), o.pcie_frac,
                    (long long) o.conversation_cache_mib, o.conversation_cache_slots,
                    (long long) o.conversation_cache_min_free_mib, o.conversation_cache_min_tokens, (long long) o.turn_token,
                    (long long) o.tail_role_token, o.vram_elastic && xcache.segmented() ? 1 : 0,
                    o.batch > 0 ? (" batch_slots=" + std::to_string(o.batch) +
                                   " slot_cache=" + std::to_string(o.prompt_cache > 0 ? 1 : 0) +
                                   " slot0_solo=" + std::to_string(slot0_is_solo ? 1 : 0) +
                                   " solo_any_slot=" + std::to_string(slot0_is_solo ? 1 : 0) +
                                   " joint_rows=" + std::to_string(joint_rows())).c_str() : "",
                    quant_label.c_str(), gpu_ids.c_str());
    }
}

Flow QfnRuntime::run_request() {
    QfnRequest request(*this);
    return request.execute();
}

int QfnRuntime::init_before_input() {
    if (const int code = init_prompt()) return code;
    if (const int code = init_verify()) return code;
    if (const int code = init_conversations()) return code;
    return init_tiers();
}

int QfnRuntime::init_after_input() {
    if (const int code = init_memory()) return code;
    if (const int code = capture_windows()) return code;
    return init_batch();
}

void QfnRuntime::at_exit() {
    for (int st = 0; st < std::max(n_stages, 1); ++st)
        for (const std::string& r : stage_ver(st).route_report()) qwada::log::info("qwada serve", "%s", r.c_str());
    save_profile("exit");   // QUIT, or the server closed stdin
    homes_thr.join();
    src.homes_drop(homes_job);
}

int run(Context& context) {
    QfnRuntime runtime(context);
    runtime.pres_ = qwada::models::qwen4exp::tokenizer::pretokenizers();
    runtime.pre_ = runtime.pres_.front();
    return runtime.execute();
}

}  // namespace qwada::models::qwen4exp::serve
