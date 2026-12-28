// src/models/qwen4exp/serve/vision.cpp - vision operations for the persistent engine.
#include "qwada/models/qwen4exp/shared_names.hpp"
#include "qfn_state.hpp"

#include <future>

namespace qwada::models::qwen4exp::serve {

// ---- ENC <image> <out> [<image> <out> ...] (--vision), between requests and between batch windows.  The
// images are decoded on the host first; then the encoder borrows the last expert-cache slots (the prompt path's
// way: their rows are marked missing for the time), uploads its weights from the pinned copy, encodes each
// image on its own stream, and the slots get their experts back from RAM.  The decoding slots' windows run between the
// encoder's stages, as they do between a prompt read's layers, and beside the host's work on the images.
// One reply line per image: `ENC OK <n> <nx> <ny> <ms>`, or a single `ENC ERR <message>`.
Flow QfnRuntime::enc_command(const std::string& cmd) {
    idle_prompt.reset();
    auto reply_err = [&](const std::string& m, bool logged = false) {
        if (!logged) qwada::log::warn("qwada serve", "image encoder: refused: %s", m.c_str());
        std::printf("ENC ERR %s\n", m.c_str());
        std::fflush(stdout);
    };
    if (!o.vision_in_engine) { reply_err("this engine was started without --vision"); return Flow::next; }
    if (pf_parts.size() != 1 || pf_parts[0].first < 0 || !stages.empty()) {
        reply_err("the in-engine image encoder needs one GPU's expert cache with a prompt lend region");
        return Flow::next;
    }
    std::vector<std::string> words;
    {
        size_t pos = 3;
        for (;;) {
            pos = cmd.find_first_not_of(' ', pos);
            if (pos == std::string::npos) break;
            const size_t end = cmd.find(' ', pos);
            words.push_back(cmd.substr(pos, end == std::string::npos ? std::string::npos : end - pos));
            if (end == std::string::npos) break;
            pos = end;
        }
    }
    if (words.empty() || words.size() % 2 != 0) { reply_err("expected: ENC <image> <output> [<image> <output> ...]"); return Flow::next; }
    const auto t0 = Clock::now();
    // the slots' windows while a worker thread is busy; false when one failed
    const auto windows_until = [&](const std::future<std::string>& work) {
        while (work.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            if (!batch_on()) work.wait();
            else if (!batch_step()) return false;
        }
        return true;
    };
    struct Job { std::string out; qwada::vision::Image canvas; };
    std::vector<Job> jobs;
    qwada::vision::Geometry geo;
    if (o.vision_max_tokens > 0) geo.max_tokens = o.vision_max_tokens;
    int max_patches = 0;
    std::future<std::string> decoding = std::async(std::launch::async, [&]() -> std::string {
        for (size_t i = 0; i < words.size(); i += 2) {
            const std::vector<uint8_t> bytes = qwada::vision::read_picture(words[i]);
            qwada::vision::Image img;
            std::string ierr;
            if (bytes.empty() || !qwada::vision::decode_image(bytes.data(), bytes.size(), img, ierr)) return "cannot read the image " + words[i];
            const qwada::vision::Size sz = qwada::vision::fit_size(img.w, img.h, geo);
            jobs.push_back({words[i + 1], qwada::vision::to_canvas(std::move(img), sz)});
            max_patches = std::max(max_patches, sz.w / 16 * (sz.h / 16));
        }
        return {};
    });
    if (!windows_until(decoding)) return Flow::error;
    if (const std::string de = decoding.get(); !de.empty()) { reply_err(de); return Flow::next; }
    const int tokens = std::max(max_patches / 4, geo.min_tokens);
    const auto t_dec = Clock::now();
    // the work that touches the cache starts from a quiet cache and device
    std::string e;
    if (ba_job) { ba_thr.join(); ba_job = false; }
    if (!ver.wait_commit(e)) { reply_err(e); return Flow::next; }
    apply_pending(true);
    if (!xq_drain()) { reply_err("an adaptive swap failed"); return Flow::next; }
    if (cudaDeviceSynchronize() != cudaSuccess) { reply_err(std::string("device: ") + cudaGetErrorString(cudaGetLastError())); return Flow::next; }
    PfPart& p = pf_parts[0];
    if (!p.lent.empty()) { reply_err("a prompt's loan is still out"); return Flow::next; }
    const int64_t k = serve_loans::cache_slots_for(*p.cache, vis_enc.arena_bytes(tokens));
    // the room: the cache's tail down to the first slot whose expert has no RAM copy to refill it from (never
    // less than the prompt path's loan region, which always has one)
    auto lendable = [&]() -> int64_t {
        std::vector<uint8_t> in_ram;
        if (srcp == &src && src.complement_ready()) {
            in_ram.resize(host_res.size());
            for (size_t i = 0; i < host_res.size(); ++i)
                in_ram[i] = src.resident_blob((int64_t) i / g.n_expert, (int64_t) i % g.n_expert) != nullptr;
        }
        const int64_t floor = qwada::program::image_lend_floor(host_res, in_ram, p.cache->slots());
        int64_t r = p.cache->slots() - std::min<int64_t>(floor, p.first);
        if (batch_on()) r = std::min<int64_t>(r, kLendCapDecoding);
        return r;
    };
    int64_t room = lendable();
    // short of room: the elastic KV gives back the cells no session holds (idle slots first), and the cache
    // maps that VRAM again; the sessions take cells back on demand after the encode
    int64_t kv_given = 0;
    if (k > room && kv_floor > 0 &&
        !kv_give_back((int64_t) live.size(), nullptr, -1, [&] { room = lendable(); return k <= room; }, kv_given, e)) {
        reply_err(e);
        return Flow::next;
    }
    if (k <= 0 || k > room) {
        qwada::log::warn("qwada serve", "image encoder: refused, %lld cache slots needed, %lld lendable "
                             "(cache %lld slots, %lld KV cells given back, the rest held by the sessions)",
                     (long long) k, (long long) room, (long long) p.cache->slots(), (long long) kv_given);
        reply_err("the image needs " + std::to_string((long long) k) + " expert-cache slots and " +
                  std::to_string((long long) room) + " can be lent" +
                  (kv_floor > 0 ? ", with every spare KV cell given back" : ""), true);
        return Flow::next;
    }
    if (kv_given > 0)
        qwada::log::info("qwada serve", "image encoder: %lld KV cells given back for %lld cache slots",
                     (long long) kv_given, (long long) k);
    const int32_t first = (int32_t) (p.cache->slots() - k);
    if (batch_on() && !move_routed_below(first, "image encoder", e)) { reply_err(e); return Flow::next; }
    for (int64_t l = p.lb; l < p.le; ++l)
        for (int64_t ex = 0; ex < g.n_expert; ++ex) {
            const size_t i = (size_t) (l * g.n_expert + ex);
            if (host_res[i] >= first) {
                p.lent.emplace_back((int32_t) i, host_res[i]);
                host_res[i] = qwada::core::kNotResident;
            }
        }
    res_upload();
    const auto t_lent = Clock::now();
    std::vector<std::array<double, 4>> done;   // n, nx, ny, ms
    std::string eerr;
    // the slots get their experts back from RAM, in the same slots: those under the encoder's weights while its later
    // layers still run on the last image, the rest after it
    std::sort(p.lent.begin(), p.lent.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    const size_t total = part_bytes(p, first);
    size_t refilled = 0;
    const auto refill_to = [&](size_t bytes, cudaEvent_t after) -> bool {
        const auto ends = [&](int32_t slot) { return total - (slot + 1 < p.cache->slots() ? (size_t) part_bytes(p, slot + 1) : 0); };
        if (refilled == p.lent.size() || ends(p.lent[refilled].second) > bytes) return true;
        if (after && cudaStreamWaitEvent((cudaStream_t) 0, after, 0) != cudaSuccess) { e = "the refill cannot wait for the encoder"; return false; }
        for (; refilled < p.lent.size() && ends(p.lent[refilled].second) <= bytes; ++refilled) {
            const auto& [i, slot] = p.lent[refilled];
            const uint8_t* b = srcp->blob(i / g.n_expert, i % g.n_expert);
            const int64_t nb = (int64_t) qwada::kernels::cpu::expert_layout().blob_bytes(i / g.n_expert);
            if (b == nullptr) e = "an expert has no RAM copy";
            if (b == nullptr || !p.cache->fill_slot_queued(slot, b, e, nb)) return false;
        }
        return true;
    };
    // the slots' windows between two stages, paced as those between a prompt read's layers
    double patches = 0, behind = 0;
    for (const Job& j : jobs) patches += (double) j.canvas.w * j.canvas.h;
    bool window_failed = false;
    Clock::time_point from = Clock::now(), last = from;   // `from` leaves the windows' own time out
    const auto window = [&](double done) -> bool {
        if (!batch_on()) return true;
        const Clock::time_point now = Clock::now();
        const auto since = [&](Clock::time_point t) { return std::chrono::duration<double, std::milli>(now - t).count(); };
        const double pace = kReadPerWindow * window_ms;
        if (since(last) < pace || since(from) * (1 - done) < done * pace / 2) return true;
        ov_active = in_encode = true;
        window_failed = !batch_step();
        ov_active = in_encode = false;
        last = Clock::now();
        from += last - now;
        return !window_failed;
    };
    std::vector<std::future<std::string>> writes;
    bool ok = vis_enc.attach(p.cache->device_slot(first), part_bytes(p, first), tokens, eerr);
    if (!ok && eerr.empty()) eerr = "the encoder could not be placed";
    const auto t_up = Clock::now();
    for (size_t i = 0; ok && i < jobs.size(); ++i) {
        const Job& j = jobs[i];
        const auto ti = Clock::now();
        const double share = (double) j.canvas.w * j.canvas.h / patches;
        std::vector<float> out;
        qwada::vision::CudaEncoder::PassedFn passed;
        qwada::vision::CudaEncoder::BetweenFn between;
        if (i + 1 == jobs.size()) passed = refill_to;
        if (batch_on()) between = [&](double done) { return window(behind + done * share); };
        if (!vis_enc.encode(j.canvas, out, {}, passed, between)) { ok = false; eerr = "the vision encoder failed: " + vis_enc.last_error(); break; }
        behind += share;
        const int nx = j.canvas.w / 32, ny = j.canvas.h / 32, n = nx * ny, n_embd = (int) g.n_embd;
        writes.push_back(std::async(std::launch::async, [&path = j.out, out = std::move(out), n, nx, ny, n_embd]() -> std::string {
            std::FILE* fo = std::fopen(path.c_str(), "wb");
            if (!fo) return "cannot write " + path;
            const int32_t hdr[5] = {0x31455653, n, nx, ny, n_embd};
            const bool wrote = (int) (out.size() / (size_t) n_embd) == n && std::fwrite(hdr, sizeof hdr, 1, fo) == 1 &&
                               std::fwrite(out.data(), sizeof(float) * (size_t) n_embd, (size_t) n, fo) == (size_t) n;
            return std::fclose(fo) == 0 && wrote ? std::string() : "short write to " + path;
        }));
        done.push_back({(double) n, (double) nx, (double) ny,
                        std::chrono::duration<double, std::milli>(Clock::now() - ti).count()});
    }
    vis_enc.detach();
    if (window_failed) return Flow::error;
    const auto t_enc = Clock::now();
    if (!refill_to(SIZE_MAX, nullptr) || !p.cache->sync_queued(e)) {
        qwada::log::error("qwada serve", "image encoder: refilling the expert cache failed: %s", e.c_str());
        reply_err("refilling the expert cache failed: " + e, true);
        return Flow::next;
    }
    const int64_t n_lent = (int64_t) p.lent.size();
    for (const auto& [i, slot] : p.lent) host_res[(size_t) i] = slot;   // their copies have landed
    p.lent.clear();
    p.lent_chunk = 0;
    p.first_now = -1;   // the prompt path lays its buffers out again at its next loan
    res_upload();
    const auto ms = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    qwada::log::info("qwada serve", "image encoder: %zu image(s) up to %d tokens in %lld cache slots (%.2f GiB), "
                         "%lld expert rows lent; decode %.0f ms, lend %.0f ms, weights %.0f ms, encode %.0f ms, refill %.0f ms",
                 jobs.size(), tokens, (long long) k, (double) vis_enc.arena_bytes(tokens) / 1073741824.0, (long long) n_lent,
                 ms(t0, t_dec), ms(t_dec, t_lent), ms(t_lent, t_up), ms(t_up, t_enc), ms(t_enc, Clock::now()));
    for (std::future<std::string>& w : writes) {
        if (!windows_until(w)) return Flow::error;
        if (const std::string we = w.get(); ok && !we.empty()) { ok = false; eerr = we; }
    }
    if (!ok) { reply_err(eerr); return Flow::next; }
    for (const auto& d : done) std::printf("ENC OK %d %d %d %.0f\n", (int) d[0], (int) d[1], (int) d[2], d[3]);
    std::fflush(stdout);
    return Flow::next;
}

}  // namespace qwada::models::qwen4exp::serve
