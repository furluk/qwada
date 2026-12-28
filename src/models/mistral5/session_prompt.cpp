// src/models/mistral5/session_prompt.cpp - a session's reads: long ones in passes of the prompt path, short ones as decode
// windows.
#include "models/mistral5/session.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <future>

namespace qwada::models::mistral5 {

namespace {
constexpr int kReportRows = 512;   // rows read as windows between two progress reports
constexpr int kPassFrom = 33;      // rows from which a pass beats windows
constexpr int kNoReader = -1;      // the slot of a picture being encoded
constexpr int kBeside = 1024, kBesideShare = 64;   // positions another slot may take beside a read: these, and one a so many rows
}  // namespace

model::Beside Session::between(const std::function<model::Beside(double, bool)>& windows, int reader, double share, bool waiting,
                               std::string& err) const {
    if (!windows || !m_.experts().has_cpu() || !win_.beside(reader)) return model::Beside::none;
    const model::Beside b = windows(share, waiting);
    if (b == model::Beside::failed) err = "a window beside the read failed";
    return b;
}

// The rows in passes, spread evenly.
bool Session::read_passes(const model::PrefillRequest& r, const float* embeddings, bool& stopped, std::string& err) {
    PromptPath& path = win_.prompt();
    const int R = path.chunk_rows(), chunks = (r.n_tokens + R - 1) / R, passes = (chunks + path.pass_chunks() - 1) / path.pass_chunks();
    PromptState st;
    const std::vector<SdsaCache> caches = win_.caches(st_.id);
    st.gs = win_.gs(st_.id), st.gconv = win_.gconv(st_.id), st.caches = caches.data(), st.h_last = win_.tap(st_.id);
    st.mtp = m_.mtp() ? &caches.back() : nullptr;
    for (int i = 0, at = 0; i < passes; ++i) {
        const int to = (int) ((int64_t) r.n_tokens * (i + 1) / passes);
        PromptPass p;
        p.tokens = r.tokens + at;
        p.embeddings = embeddings ? embeddings + (size_t) at * g_.n_embd : nullptr;
        p.rows = to - at;
        p.chunks = (p.rows + R - 1) / R;
        p.pos = r.pos + at;
        p.before = p.pos > 0 && st_.mtp_next == p.pos - 1;
        p.follows = i + 1 < passes;
        p.step = [&](double share, bool waiting) {
            if (r.live) r.live(at + (int) (share * p.rows));
            const model::Beside b = between(r.between, st_.id, (at + share * p.rows) / r.n_tokens, waiting, err);
            return r.stop && r.stop() ? model::Beside::failed : b;
        };
        if (!path.pass(p, st, stopped, err) || !err.empty()) return false;
        if (stopped) return true;
        at = to;
        st_.mtp_next = m_.mtp() ? r.pos + at - 1 : 0;
        st_.win_pos = r.pos + at;
        st_.win_rows = 0;
        if (r.progress && p.follows) r.progress(at);
        if (p.follows && r.pause && r.pause(at)) return true;
    }
    return true;
}

bool Session::read_windows(const model::PrefillRequest& r, const float* embeddings, bool& stopped, std::string& err) {
    int reported = 0;
    for (int t0 = 0; t0 < r.n_tokens; t0 += kRows) {
        if (r.stop && r.stop()) return stopped = true;
        const int n = std::min(kRows, r.n_tokens - t0);
        const Lane lane{&st_, r.tokens + t0, n, r.pos + t0, embeddings ? embeddings + (size_t) t0 * g_.n_embd : nullptr};
        if (!win_.settle(&lane, 1, err) || !win_.forward(&lane, 1, 0, err)) return false;
        if (t0 + n < r.n_tokens && between(r.between, st_.id, (double) (t0 + n) / r.n_tokens, false, err) == model::Beside::failed) return false;
        if (r.live) r.live(t0);
        if (r.progress && t0 + n - reported >= kReportRows) r.progress(reported = t0 + n);
    }
    return true;
}

model::Result Session::prefill_chunk(const model::PrefillRequest& r) { return read(r, nullptr); }

model::Result Session::prefill_embeddings(const model::PrefillRequest& r, const float* rows) {
    const std::vector<int32_t> tokens((size_t) std::max(r.n_tokens, 0), g_.img_token);
    model::PrefillRequest pads = r;
    pads.tokens = tokens.data();
    return read(pads, rows);
}

// The request's rows, their embeddings the tokens' or the ones given.
model::Result Session::read(const model::PrefillRequest& r, const float* embeddings) {
    std::string err;
    if (r.n_tokens < 1) return {};
    if (st_.stale && r.pos > 0) return fail("a failed call left the conversation's state unknown: start it over");
    if (r.pos + r.n_tokens > m_.context()) return fail("the prompt runs past --max-context");
    if (!m_.place_experts(err)) return fail(err);
    if (m_.mtp()) win_.vocab().note(r.tokens, r.n_tokens);
    st_.stale = true;   // until the rows are in: a stopped read leaves it set, nothing continues from there
    head_rows_ = 0;
    bool room = r.n_tokens >= kPassFrom, stopped = false;
    const int rows = std::max(r.n_tokens, r.total_tokens);
    const int64_t end = std::min(r.pos + rows, m_.context());
    if (!win_.hold(st_.id, end, err)) return fail(err);
    if (room && (!settle(r.pos, err) || !win_.bring(st_.id, r.pos, rows, err) || (r.between && !win_.ahead(st_.id, kBeside + rows / kBesideShare, err)) ||
                 !win_.prompt().begin(r.n_tokens, end, room, err)))
        return fail(err);
    if (!win_.prompt().follow()) return fail("the prompt's stream failed");
    if (!(room ? read_passes(r, embeddings, stopped, err) : read_windows(r, embeddings, stopped, err))) return fail(err);
    if (cudaStreamSynchronize(win_.stream()) != cudaSuccess || !win_.prompt().wait()) return fail("the prompt failed");
    if (m_.experts().failed(err)) return fail(err);
    if (!r.more && !win_.prompt().end(err)) return fail(err);
    st_.stale = stopped;
    return {};
}

void Session::end_prompt() {
    std::string err;
    if (!win_.prompt().end(err)) st_.stale = true;
}

// The picture's rows of the prompt: the encoder's cells, and after each line of them the break's or the end's embedding. The
// encoder works in slots borrowed from the experts' copies.
model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                    const std::function<model::Beside(double, bool)>& between) {
    const ImageEncoder& enc = m_.encoder();
    if (!enc.loaded()) return {model::Status::NotImplemented, "mistral5: started without --vision"};
    std::string err;
    Picture pic;
    if (!m_.place_experts(err) || !win_.prompt().end(err)) return fail(err);
    const auto beside = [&](double share, std::string& e) { return this->between(between, kNoReader, share, false, e) != model::Beside::failed; };
    {
        std::string bad;
        std::future<bool> opened = std::async(std::launch::async, [&] { return enc.open(data, bytes, pic, bad); });
        bool ok = true;
        while (opened.wait_for(std::chrono::milliseconds(1)) != std::future_status::ready) ok = ok && beside(0, err);
        if (!opened.get()) return fail(bad);
        if (!ok) return fail(err);
    }
    if (between && !win_.ahead(kNoReader, kBeside, err)) return fail(err);
    if (cudaStreamSynchronize(win_.stream()) != cudaSuccess) return fail("the session stream failed");
    Experts& ex = m_.experts();
    ex.turn();
    if (!ex.settle(err)) return fail(err);
    const uint64_t need = enc.region_bytes(pic.plan);
    const int64_t lent = (int64_t) ((need + (uint64_t) ex.slot_bytes() - 1) / (uint64_t) ex.slot_bytes());
    uint8_t* region = lent <= ex.lendable() ? ex.lend(lent) : nullptr;
    void* own = nullptr;
    if (!region && cudaMalloc(&own, need) != cudaSuccess) {
        cudaGetLastError();
        return fail("no VRAM for the image encoder (" + std::to_string(need >> 20) + " MiB)");
    }
    std::vector<float> cells;
    std::function<bool(double, std::string&)> step;
    if (between) step = beside;
    win_.keep_still(true);
    const bool ok = enc.run(pic, region ? region : static_cast<uint8_t*>(own), step, cells, err);
    win_.keep_still(false);
    if (own) cudaFree(own);
    std::string back;
    if (cudaStreamSynchronize(win_.stream()) != cudaSuccess) return fail("the session stream failed");
    if (region && !ex.restore(back)) return fail(back);
    if (!ok) return fail(err);
    const size_t E = (size_t) g_.n_embd, line = (size_t) pic.plan.cols * E;
    n_rows = pic.plan.block_rows();
    rows.resize((size_t) n_rows * E);
    float* to = rows.data();
    for (int y = 0; y < pic.plan.rows; ++y) {
        to = std::copy_n(cells.data() + (size_t) y * line, line, to);
        const uint16_t* row = m_.embedding_host() + (size_t) (y + 1 < pic.plan.rows ? g_.img_break : g_.img_end) * E;
        to = std::transform(row, row + E, to, [](uint16_t v) { return std::bit_cast<float>((uint32_t) v << 16); });
    }
    return {};
}

}  // namespace qwada::models::mistral5
