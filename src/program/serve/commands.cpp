// src/program/serve/commands.cpp - scheduling and protocol command dispatch.
#include "state.hpp"
#include "../cli/tokens.hpp"

namespace qwada::program::serve {

namespace {
// the busy clock runs while a request or a batch window does
struct BusyClock {
    double& total;
    bool& on;
    Clock::time_point t0;
    BusyClock(double& total_, bool& on_, Clock::time_point& from) : total(total_), on(on_), t0(Clock::now()) {
        from = t0;
        on = true;
    }
    ~BusyClock() {
        total += std::chrono::duration<double>(Clock::now() - t0).count();
        on = false;
    }
};

/// Shows this engine's cards to CUDA programs that start from now on, or hides them (--exclusive-cuda).
bool show_cards(bool show, std::string& err) {
    if (show) {
        qwada::platform::cuda_release();
        return true;
    }
    int n = 0;
    cudaGetDeviceCount(&n);
    for (int d = 0; d < n; ++d) {
        std::string bus, note;
        err = "the card has no PCI bus id";
        if (!qwada::core::device_pci_bus_id(d, bus) || !qwada::platform::cuda_claim(bus, note, err)) return false;
    }
    return true;
}
}  // namespace

uint64_t picture_hash(int64_t n, int64_t nx, int64_t ny, const float* rows, size_t count) {
    // four lanes, so a step does not wait for the last one's product
    constexpr uint64_t kPrime = 0x9E3779B185EBCA87ull;
    const auto mix = [](uint64_t h, uint64_t w) { h = (h ^ w) * kPrime; return h ^ (h >> 32); };
    uint64_t lane[4] = {(uint64_t) n, (uint64_t) nx, (uint64_t) ny, (uint64_t) count};
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        uint64_t w[4];
        std::memcpy(w, rows + i, sizeof w);
        for (int k = 0; k < 4; ++k) lane[k] = mix(lane[k], w[k]);
    }
    for (; i < count; ++i) {
        uint32_t w;
        std::memcpy(&w, rows + i, sizeof w);
        lane[0] = mix(lane[0], w);
    }
    uint64_t h = kPrime;
    for (const uint64_t l : lane) h = mix(h, l);
    return h;
}

std::vector<ImgKey> Runtime::imgs_below(const std::vector<ImgKey>& all, int64_t L) {
    std::vector<ImgKey> v;
    for (const ImgKey& k : all) if (k.start < L) v.push_back(k);
    return v;
}

bool Runtime::batch_on() { for (const BSlot& b : bs) if (b.active) return true; return false; }

// The reader owns input framing. Leave the command queued until the writer
// returns its borrowed buffers. A model swap must drain instead of yielding.
bool Runtime::capture_interrupted() {
    std::lock_guard<std::mutex> lk(in_mu);
    return !in_lines.empty() && in_lines.front() != "QUIT";
}

Flow Runtime::dispatch() {
    bool got = false;
    if (joint_due > 0 && !(got = next_line_within(line, kJointDueMs) == 1)) joint_due = 0;
    if (batch_on() || windows_in_flight()) {
        if (!got && !try_next_line(line)) {
            const BusyClock busy(busy_s, busy_on, busy_from);
            if (!next_batch_window()) return Flow::error;
            capture_due = true;
            return Flow::next;
        }
        if (line.rfind("BSTOP ", 0) != 0 && !drain_windows()) return Flow::error;
    } else {
        bool parking = true;
        if (!got && capture_due && o.conversation_cache_dynamic) {
            capture_due = false;
            got = try_next_line(line);
            if (!got) capture_idle();
        }
        // The conversations whose time in VRAM is up leave now, one of them even before a waiting request: it runs with
        // the experts they displaced.
        std::string pe;
        while (park_idle_engine(pe) && !got && !(got = try_next_line(line))) {}
        if (!pe.empty()) { std::printf("ERR %s\n", pe.c_str()); return Flow::error; }
        // After a second, service other idle slots and the VRAM timeout.
        if (!got) report_cache();
        while (!got && (disk.enabled() || parking)) {
            const int r = next_line_within(line, 1000);
            if (r < 0) return Flow::quit;
            got = r == 1;
            while (!got && !(got = try_next_line(line)) && disk.enabled() && spill_to_disk(false, 1) > 0) {}
            if (got) break;
            parking = parking && park_idle_engine(pe);
            if (pe.empty()) (void) release_spare_cells(pe);
            report_cache();
            if (!pe.empty()) { std::printf("ERR %s\n", pe.c_str()); return Flow::error; }
            if (!parking) break;
        }
        while (!got && (cache_pending || (o.conversation_cache_dynamic && conversations && conversations->bytes()))) {
            const size_t before = conversations->bytes();
            trim_conversations();
            if (cache_pending || conversations->bytes() != before) report_cache();
            const int r = next_line_within(line, 1000);
            if (r < 0) return Flow::quit;
            got = r == 1;
        }
        if (!got && !next_line(line)) return Flow::quit;
    }
    if (line == "CACHE_WATCH") {
        cache_watch = true;
        return Flow::next;
    }
    // --batch: BSTOP <slot> ends that slot at its next batch window; BGEN <slot> <max_new> ... reads the
    // request's prompt and first token as a GEN 1, then continues it in that slot
    if (line.rfind("BSTOP ", 0) == 0) {
        const int b = std::atoi(line.c_str() + 6);
        if (b >= 0 && b < (int) bs.size()) bs[(size_t) b].stop = true;
        return Flow::next;
    }
    if (line.rfind("BSCRIPT ", 0) == 0) {   // BSCRIPT <slot> <seed> <id,id,...>: before the slot's BGEN
        script_command(line);
        return Flow::next;
    }
    if (line.rfind("BYIELD", 0) == 0) return Flow::next;   // for a prompt read that has ended meanwhile
    if (line.rfind("ENC ", 0) == 0) {   // the in-engine image encoder, between requests and windows
        return enc_command(line);
    }
    if (line.rfind("PROBE", 0) == 0) {   // between requests, not a request (qwada-probe's commands)
        std::string perr;
        ckd_finish();
        if (batch_on()) perr = "PROBE: not while batch slots are decoding";
        else probe_command(line, perr);
        if (!perr.empty()) std::printf("ERR %s\n", perr.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    if (line.rfind("VRAM", 0) == 0) {   // between requests, not a request
        std::string verr;
        ckd_finish();
        if (batch_on()) verr = "VRAM: not while batch slots are decoding";
        else vram_command(line, verr, false);
        if (!verr.empty()) std::printf("ERR %s\n", verr.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    if (line == "CUDA hide" || line == "CUDA show") {   // --exclusive-cuda turned on or off; reply: CUDA hidden=0|1
        std::string cerr;
        const bool hide = line == "CUDA hide";
        if (show_cards(!hide, cerr)) {
            o.exclusive_cuda = hide;
            std::printf("CUDA hidden=%d\n", (int) hide);
        } else {
            std::printf("ERR CUDA: %s\n", cerr.c_str());
        }
        std::fflush(stdout);
        return Flow::next;
    }
    // SLEEP / WAKE, between requests: the expert cache gives its VRAM back down to its smallest size (every
    // expert keeps a RAM copy and the slot it held is remembered), so the process can be suspended with little
    // VRAM left to save; WAKE maps the cache again and puts each expert back in its slot.  Reply: a VRAM line.
    // `SLEEP cache`: nothing suspends the process after it, so what else it holds stays ready.
    if (line == "SLEEP" || line == "SLEEP cache" || line == "WAKE") {
        std::string verr;
        const Sleep to = line == "WAKE" ? Sleep::awake : line == "SLEEP" ? Sleep::suspended : Sleep::cache;
        ckd_finish();
        if (batch_on()) {
            verr = line + ": not while batch slots are decoding";
        } else {
            // other CUDA programs may use the cards while the engine sleeps, and not once its VRAM comes back
            std::string cerr;
            if (o.exclusive_cuda && to == Sleep::awake && !show_cards(false, cerr))
                qwada::log::warn("qwada serve", "WAKE: --exclusive-cuda: %s", cerr.c_str());
            sleep_command(to, verr);
            if (o.exclusive_cuda && to != Sleep::awake && verr.empty()) show_cards(true, cerr);
        }
        // asleep, the driver holds the engine's GPU state in RAM until the wake: the RAM guard judges no reading
        // then (no shed, no admission wait from it), and judges a fresh one at the wake
        if (to == Sleep::suspended && verr.empty()) qwada::platform::ram_guard_pause(true);
        if (to == Sleep::awake) qwada::platform::ram_guard_pause(false);
        if (!verr.empty()) std::printf("ERR %s\n", verr.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    if (line.rfind("ERR_LINE ", 0) == 0) {
        std::printf("ERR %s\n", line.c_str() + 9);
        std::fflush(stdout);
        return Flow::next;
    }
    qwada::platform::ram_guard_pause(false);   // a request without a WAKE first: the guard judges again
    admit_slot = -1;
    solo_slot = -1;
    if (line.rfind("SGEN ", 0) == 0 || line.rfind("SGENI ", 0) == 0) {   // SGEN <slot> <max_new> ...: a GEN in that slot
        const bool simg = line.rfind("SGENI ", 0) == 0;
        char* e1 = nullptr;
        const long b = std::strtol(line.c_str() + (simg ? 6 : 5), &e1, 10);
        if (!slot0_solo() || bs.empty() || b < 0 || b >= (long) bs.size() || bs[(size_t) b].active || e1 == line.c_str() + (simg ? 6 : 5)) {
            std::printf("ERR SGEN: no such free slot or slot 0 is not the solo session\n");
            std::fflush(stdout);
            return Flow::next;
        }
        solo_slot = (int) b;
        line = std::string(simg ? "GENI" : "GEN") + e1;
    }
    if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
        const bool bimg = line.rfind("BGENI ", 0) == 0;
        char* e1 = nullptr;
        const long b = std::strtol(line.c_str() + (bimg ? 6 : 5), &e1, 10);
        char* e2 = nullptr;
        const long long mn = std::strtoll(e1, &e2, 10);
        if (bs.empty() || b < 0 || b >= (long) bs.size() || bs[(size_t) b].active || mn < 1 || e2 == e1) {
            std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", o.batch);
            std::fflush(stdout);
            return Flow::next;
        }
        admit_slot = (int) b;
        admit_max_new = mn;
        if (joint_due > 0) --joint_due;
        line = std::string(bimg ? "GENI 1" : "GEN 1") + e2;
    }
    between_requests(line);
    if (line == "QUIT") return Flow::quit;
    // the watchdog watches a request from here until this iteration ends, whichever way it ends
    struct BusyScope {
        BusyScope() { qwada::core::progress().busy.store(true); qwada::core::progress_at("request"); }
        ~BusyScope() { qwada::core::progress().busy.store(false); qwada::core::progress_at("idle"); }
    } busy_scope;
    const BusyClock busy(busy_s, busy_on, busy_from);
    capture_due = true;
    return line.rfind("BREAD ", 0) == 0 ? joint_command() : run_request();
}

}  // namespace qwada::program::serve
