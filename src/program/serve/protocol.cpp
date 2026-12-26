// src/program/serve/protocol.cpp - protocol operations for the persistent engine.
#include "state.hpp"
#include "token_pages.hpp"
#include "qwada/core/device.hpp"

namespace qwada::program::serve {

// ---- what the watchdog prints before it stops a stalled engine
struct MemSample {
    unsigned long long faults = 0, rss_mib = 0, avail_mib = 0, commit_mib = 0;   // faults: hard
};
MemSample mem_sample() {
    const qwada::platform::ProcessMemory p = qwada::platform::process_memory();
    MemSample m;
    m.faults = p.faults;
    m.rss_mib = p.rss_mib;
    m.avail_mib = p.avail_mib;
    m.commit_mib = p.commit_mib;
    return m;
}

// the stage the watchdog names: "<where> <detail>", and the prompt chunk a batched read is in
std::string stage_text() {
    const qwada::core::Progress& p = qwada::core::progress();
    std::string s = std::string(p.where.load()) + " " + std::to_string((long long) p.detail.load());
    if (const int64_t c = p.chunk.load(); c >= 0) s += " of the prompt chunk from token " + std::to_string((long long) c);
    return s;
}

// the engine's threads in uninterruptible sleep (state D - almost always waiting for the disk), and where
// (wchan): many threads in blk_io_schedule is a disk that cannot keep up, not a deadlock in the engine
void disk_wait_threads(std::FILE* f) {
    const qwada::platform::ThreadWaits w = qwada::platform::threads_in_disk_wait();
    if (w.threads == 0) return;
    std::string list;
    for (const auto& [name, n] : w.where) list += (list.empty() ? " (" : ", ") + name + " x" + std::to_string(n);
    if (!list.empty()) list += ")";
    std::fprintf(f, "  threads waiting on the disk (state D): %d of %d%s%s\n", w.waiting, w.threads, list.c_str(),
                 w.waiting > 0 ? " - the engine is waiting for the drive: a rotational or failing disk with --ple-io "
                               "direct (--ple-io ram), or a drive too slow for the reads asked of it" : "");
}

void stall_report(std::FILE* f, uint64_t layers_during) {
    qwada::core::Progress& p = qwada::core::progress();
    std::fprintf(f, "qwada serve: error: stall report (engine %s): stage \"%s\" for %lld s; %llu layers served since the "
                    "last finished step (0 = stopped, more = slow)\n", QWADA_VERSION, stage_text().c_str(),
                 (long long) ((qwada::core::progress_now_ms() - p.since_ms.load()) / 1000),
                 (unsigned long long) layers_during);
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            std::fprintf(f, "  2 s later:\n");
        }
        if (auto fn = qwada::core::diag_pool_fn().load()) fn(f);
        if (auto fn = qwada::core::diag_verify_fn().load()) fn(f);
        disk_wait_threads(f);
        const MemSample m = mem_sample();
        std::fprintf(f, "  memory: %llu MiB resident, %llu MiB %s, %llu MiB RAM available; %llu %s\n", m.rss_mib,
                     m.commit_mib,
                     "in swap", m.avail_mib, m.faults, "major page faults so far"
        );
        std::fflush(f);
    }
}

bool Runtime::next_line(std::string& out) {
    std::unique_lock<std::mutex> lk(in_mu);
    in_cv.wait(lk, [&] { return !in_lines.empty() || in_eof; });
    if (in_lines.empty()) return false;
    out = std::move(in_lines.front());
    in_lines.pop_front();
    return true;
}

// the same, waiting at most `ms`: 1 a line, 0 none came, -1 the input ended
int Runtime::next_line_within(std::string& out, int ms) {
    std::unique_lock<std::mutex> lk(in_mu);
    if (!in_cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return !in_lines.empty() || in_eof; }))
        return 0;
    if (in_lines.empty()) return -1;
    out = std::move(in_lines.front());
    in_lines.pop_front();
    return 1;
}

bool Runtime::halted() {
    if (stop_req.load() || stdin_lost.load()) return true;
    if (qwada::platform::ram_guard_level() != qwada::platform::RamLevel::Critical) return false;
    ram_stop.store(true);
    return true;
}

bool Runtime::try_next_line(std::string& out) {
    std::lock_guard<std::mutex> lk(in_mu);
    if (in_lines.empty()) return false;
    out = std::move(in_lines.front());
    in_lines.pop_front();
    return true;
}

int Runtime::init_protocol() {

    text_tokenizer_note = "this pack has no tokenizer tables this engine can read";
    {
        std::vector<uint8_t> vj, mj, tj, cj;
        std::string terr;
        if (qwada::core::read_range(model_file.range("tokenizer/vocab.json"), vj, terr) &&
            qwada::core::read_range(model_file.range("tokenizer/merges.txt"), mj, terr) &&
            qwada::core::read_range(model_file.range("tokenizer/token_type.json"), tj, terr) &&
            qwada::core::read_range(model_file.range("tokenizer/tokenizer.json"), cj, terr) &&
            [&] {   // the pre-tokenizer the pack's tokenizer.json names (the adapter's first one when it lists none)
                const std::string_view json((const char*) cj.data(), cj.size());
                auto named = [&](const qwada::model::ModelAdapter::PreTokenizer& p) {
                    return json.find("\"pre\": \"" + std::string(p.name) + "\"") != std::string_view::npos;
                };
                for (const auto& p : pres_)
                    if (named(p)) { pre_ = p; return true; }
                return named(pre_);
            }()) {
            text_tokenizer.set_pretokenize(pre_.split);
            text_tokenizer.set_ignore_merges(pre_.ignore_merges);
            if (text_tokenizer.load(std::string_view((const char*) vj.data(), vj.size()),
                                    std::string_view((const char*) mj.data(), mj.size()),
                                    std::string_view((const char*) tj.data(), tj.size()), terr))
                text_tokenizer_note.clear();
            else
                text_tokenizer_note = terr;
        }
    }

    taken_seq = 0;
    stop_req.store(false);
    stdin_lost.store(false);   // set once at EOF: the peer is gone, so no request keeps running

    in_eof = false;
    // stdin is read on its own thread, so a STOP line reaches a request that is still running (the client went
    // away, or pressed Esc): the flag is checked between prompt chunks and between verify windows.
    reader_stop_.store(false);
    reader_ = std::thread([&] {
        // read(2) on the descriptor, not std::cin: glibc's exit() flushes every stdio stream and waits for
        // stdin's lock, which getline holds while it waits for input - an engine ending on an error (every
        // std::exit) would hang in exit(), and the server would wait for it forever
        std::string l, buf;
        std::vector<char> chunk(1 << 16);
        size_t scanned = 0;   // the start of `buf` that holds no line end
        TokenPages pages;
        // the next bytes of stdin, waited for in slices so that the runtime's end stops this thread before its state
        // goes; -2 when it has
        auto read_some = [&]() -> std::ptrdiff_t {
            while (!qwada::platform::pipe_wait_readable(0, 100))
                if (reader_stop_.load()) return -2;
            return (std::ptrdiff_t) qwada::platform::pipe_read(0, chunk.data(), chunk.size());
        };
        auto getline_fd = [&](std::string& out) -> bool {
            for (;;) {
                const size_t nlpos = buf.find('\n', scanned);
                if (nlpos != std::string::npos) {
                    out.assign(buf, 0, nlpos);
                    buf.erase(0, nlpos + 1);
                    scanned = 0;
                    return true;
                }
                scanned = buf.size();
                const std::ptrdiff_t n = read_some();
                if (n == -2) return false;
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) {
                    if (buf.empty()) return false;
                    out.swap(buf);
                    buf.clear();
                    scanned = 0;
                    return true;
                }
                buf.append(chunk.data(), (size_t) n);
            }
        };
        // exactly n raw bytes: what the line reader already holds, then the pipe
        auto read_exact = [&](size_t n, std::string& out) -> bool {
            while (buf.size() < n) {
                const std::ptrdiff_t got = read_some();
                if (got < 0 && errno == EINTR) continue;
                if (got <= 0) return false;
                buf.append(chunk.data(), (size_t) got);
            }
            out.assign(buf, 0, n);
            buf.erase(0, n);
            return true;
        };
        // keeps a prompt's tokens for the main loop; what its request line holds instead
        auto keep_ids = [&](std::vector<int32_t>&& ids, bool text) {
            std::lock_guard<std::mutex> lk(taken_mu);
            const uint64_t seq = ++taken_seq;
            taken_ids[seq] = {std::move(ids), text};
            while (taken_ids.size() > 2 * (size_t) TokenPages::kPages) taken_ids.erase(taken_ids.begin());   // never claimed
            return "@" + std::to_string(seq);
        };
        // GENT/SGENT/BGENT <...> <max_new> [k=v ...] <nbytes> [plain=a:b,...] + nbytes of UTF-8: tokenize here and hand
        // the main loop the matching GEN/SGEN/BGEN line, with "@<seq>" where the ids would be.  False: the input ends
        // inside the payload.
        auto take_text = [&](const std::string& head_line, std::string& line_out) -> bool {
            std::vector<std::string> tk;
            {
                std::istringstream is(head_line);
                for (std::string w; is >> w;) tk.push_back(w);
            }
            const size_t lead = tk[0] == "GENT" ? 2 : 3;   // the command, [the slot,] max_new
            std::string head = tk[0].substr(0, tk[0].size() - 1);
            long long nbytes = -1;
            std::string plain_text;
            for (size_t i = 1; i < tk.size(); ++i) {
                if (i < lead) head += " " + tk[i];
                else if (tk[i].rfind("plain=", 0) == 0) plain_text = tk[i].substr(6);
                else if (tk[i].find('=') != std::string::npos) head += " " + tk[i];
                else if (nbytes < 0) nbytes = std::atoll(tk[i].c_str());
            }
            if (tk.size() < lead || nbytes < 0 || nbytes > (1LL << 31)) {
                line_out = "ERR_LINE bad header: GENT <max_new> [k=v ...] <nbytes> [plain=a:b,...]";
                return true;
            }
            std::string payload;
            if (!read_exact((size_t) nbytes, payload)) { line_out = "ERR_LINE the prompt text was cut short"; return false; }
            if (!text_tokenizer_note.empty()) { line_out = "ERR_LINE " + text_tokenizer_note; return true; }
            std::vector<qwada::program::Tokenizer::Span> spans;
            for (size_t p = 0; p < plain_text.size();) {
                char* e1 = nullptr;
                const unsigned long long a = std::strtoull(plain_text.c_str() + p, &e1, 10);
                if (*e1 != ':') break;
                char* e2 = nullptr;
                const unsigned long long b = std::strtoull(e1 + 1, &e2, 10);
                spans.push_back({(size_t) a, (size_t) b});
                p = (size_t) (e2 - plain_text.c_str());
                if (p < plain_text.size() && plain_text[p] == ',') ++p;
            }
            std::vector<int32_t> tids;
            std::string terr;
            if (!text_tokenizer.encode(payload, true, spans, tids, terr)) { line_out = "ERR_LINE tokenizer: " + terr; return true; }
            line_out = head + " " + keep_ids(std::move(tids), true);
            return true;
        };
        // The token pages a request line names (GEN and its forms: the last field; BREAD: after each slot's colon),
        // each replaced by "@<seq>".
        auto take_pages = [&](std::string& l) {
            const bool joint = l.rfind("BREAD ", 0) == 0;
            if (!joint && l.rfind("GEN", 0) != 0 && l.rfind("SGEN", 0) != 0 && l.rfind("BGEN", 0) != 0) return;
            const auto next = [&](size_t from) {
                if (joint) return l.find(":^", from);
                const size_t last = l.rfind(' ');
                return last >= from && l.compare(last, 2, " ^") == 0 ? last : std::string::npos;
            };
            for (size_t at = next(0); at != std::string::npos; at = next(at + 1)) {
                const size_t end = std::min(l.find(' ', at + 1), l.size());
                std::vector<int32_t> ids;
                std::string perr;
                if (!pages.take(l.substr(at + 1, end - at - 1).c_str(), ids, perr)) { l = "ERR_LINE " + perr; return; }
                l.replace(at + 1, end - at - 1, keep_ids(std::move(ids), false));
            }
        };
        while (getline_fd(l)) {
            if (!l.empty() && l.back() == '\r') l.pop_back();
            if (l == "STOP") { stop_req.store(true); continue; }
            if (l.rfind("GENT ", 0) == 0 || l.rfind("SGENT ", 0) == 0 || l.rfind("BGENT ", 0) == 0) {
                std::string rewritten;
                const bool framed = take_text(l, rewritten);
                l = rewritten;
                if (!framed) {   // the input ended inside the payload: report it
                    std::lock_guard<std::mutex> lk(in_mu);
                    in_lines.push_back(l);
                    in_cv.notify_one();
                    break;
                }
            }
            take_pages(l);
            std::lock_guard<std::mutex> lk(in_mu);
            in_lines.push_back(l);
            in_cv.notify_one();
        }
        stdin_lost.store(true);
        stop_req.store(true);
        std::lock_guard<std::mutex> lk(in_mu);
        in_eof = true;
        in_cv.notify_one();
    });

    // a request also stops when the RAM guard judges the RAM critical; `ram_stop` keeps that it did, so the request
    // ends on an error instead of a cancel
    ram_stop.store(false);

    after_input_start();
    {
        // what is left once everything is allocated: a GPU filled to the brim may not fail but page, and a page-in
        // while the verify graph spins on a host flag stalls the request for good
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const int64_t free_mib = (int64_t) (free_b >> 20);
        if (free_mib >= vram_floor_mib(o.vram_reserve_mib)) {
            qwada::log::info("qwada serve", "%lld MiB of VRAM free with everything loaded", (long long) free_mib);
        } else {
            qwada::log::warn("qwada", "only %lld MiB of VRAM free, requests may stall; close other "
                                 "programs that use the GPU", (long long) free_mib);
        }
    }
    return 0;
}

// Past the driver's free figure (a negative reserve), the card's own free memory once the windows are captured is what
// stays between the engine and paging, and the other programs on the card are what can take it.
void Runtime::report_card_free() const {
    int dev = 0;
    uint64_t card_b = 0;
    if (o.vram_reserve_mib >= 0 || cudaGetDevice(&dev) != cudaSuccess) return;
    if (qwada::core::device_card_free(dev, card_b)) {
        const long long card_mib = (long long) (card_b >> 20);
        if (card_mib >= kCardFreeMib)
            qwada::log::info("qwada serve", "%lld MiB free on the card (--vram-reserve-mib %d)", card_mib, o.vram_reserve_mib);
        else
            qwada::log::warn("qwada", "only %lld MiB free on the card, requests may stall; raise --vram-reserve-mib (%d)",
                              card_mib, o.vram_reserve_mib);
    }
    std::vector<qwada::platform::GpuProcess> procs;
    if (!qwada::platform::gpu_processes(qwada::core::device_luid(dev), procs, true)) return;
    const int64_t self = qwada::platform::process_id();
    std::sort(procs.begin(), procs.end(), [](const auto& a, const auto& b) { return a.dedicated > b.dedicated; });
    std::string list;
    uint64_t total = 0, top = 0;
    int listed = 0;
    for (const qwada::platform::GpuProcess& p : procs) {
        if (p.pid == self || (p.dedicated >> 20) == 0) continue;
        total += p.dedicated;
        top = std::max(top, p.dedicated);
        if (++listed > 5) continue;
        list += (list.empty() ? "" : ", ") + (p.name.empty() ? "pid " + std::to_string((long long) p.pid) : p.name) +
                " " + std::to_string((unsigned long long) (p.dedicated >> 20)) + " MiB";
    }
    if (listed > 5) list += ", ...";
    if (listed == 0)
        qwada::log::info("qwada serve", "no other program holds memory on the card");
    else if ((top >> 20) >= (uint64_t) kOtherProgramMib)
        qwada::log::warn("qwada", "other programs hold %llu MiB on the card (%s); engine memory may move to system RAM",
                          (unsigned long long) (total >> 20), list.c_str());
    else
        qwada::log::info("qwada serve", "other programs hold %llu MiB on the card (%s)", (unsigned long long) (total >> 20),
                          list.c_str());
}

int Runtime::announce() {
    print_info();
    std::printf("INFO cache_watch=1\n");
    {
        std::string ends;
        for (const int64_t id : o.eos_ids) ends += (ends.empty() ? "" : ",") + std::to_string((long long) id);
        std::printf("INFO eos_ids=%s\n", ends.c_str());
    }
    if (text_tokenizer_note.empty()) std::printf("INFO text_prompt=1\n");
    std::printf("INFO id_pages=%d\n", TokenPages::kPages);
    // a request whose heartbeat (tokens, prompt chunks, verify windows) stops for this long is stuck on a flag nobody
    // will raise - end the engine with where it was, so the server starts it again instead of the GPU spinning
    // forever.  Before it does, it reports what every part was doing (stall_report), so one occurrence says where
    // the wait is.
    {
        const int limit = 60;   // one step (a prompt layer, a verify window) takes seconds
        if (limit > 0)
            std::thread([limit] {
                qwada::core::Progress& p = qwada::core::progress();
                uint64_t last = p.beats.load(), ticks_at = p.ticks.load();
                auto since = std::chrono::steady_clock::now();
                for (;;) {
                    std::this_thread::sleep_for(std::chrono::seconds(1));
                    const auto now = std::chrono::steady_clock::now();
                    const uint64_t b = p.beats.load();
                    if (!p.busy.load() || b != last) { last = b; ticks_at = p.ticks.load(); since = now; continue; }
                    if (now - since < std::chrono::seconds(limit)) continue;
                    qwada::log::error("qwada serve", "no progress for %d s during a request (%s) - stopping "
                                         "the engine so the server starts it again",
                                 limit, stage_text().c_str());
                    stall_report(qwada::log::stream(), p.ticks.load() - ticks_at);
                    qwada::core::release_gpu_waits(qwada::log::stream());   // no spin kernel outlives the process
                    std::abort();
                }
            }).detach();
    }
    return 0;
}

}  // namespace qwada::program::serve
