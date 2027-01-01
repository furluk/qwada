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

std::vector<int> Session::busy(const model::PrefillRequest& r) {
    std::vector<int> ids;
    if (r.decoding)
        for (const model::ModelSession* s : r.decoding()) ids.push_back(static_cast<const Session*>(s)->st_.id);
    return ids;
}

model::Beside Session::between(const std::function<model::Beside(double, bool)>& windows, int reader, double share, bool waiting,
                               std::string& err) const {
    if (!windows || !m_.experts().has_cpu() || !win_.beside(reader)) return model::Beside::none;
    const model::Beside b = windows(share, waiting);
    if (b == model::Beside::failed) err = "a window beside the read failed";
    return b;
}

Session::Reading Session::reading() const {
    Reading to;
    to.caches = win_.caches(st_.id);
    to.st = {win_.gs(st_.id), win_.gconv(st_.id), to.caches.data(), m_.mtp() ? &to.caches.back() : nullptr, win_.tap(st_.id)};
    return to;
}

void Session::read_up_to(int64_t pos) {
    st_.mtp_next = m_.mtp() ? pos - 1 : 0;
    st_.win_pos = pos;
    st_.win_rows = 0;
}

// The rows in passes, spread evenly. A mark's state comes to the host while a later pass runs, or after the last one.
bool Session::read_passes(const model::PrefillRequest& r, const float* embeddings, const std::function<bool(int)>& plan, bool& stopped, std::string& err) {
    PromptPath& path = win_.prompt();
    int R = 0, passes = 0, from = 0;   // passes of chunks of at most R rows, from row `from` on
    const auto spread = [&](int at) {
        R = path.chunk_rows(), from = at;
        const int chunks = (r.n_tokens - at + R - 1) / R;
        passes = (chunks + path.pass_chunks() - 1) / path.pass_chunks();
    };
    spread(0);
    std::vector<int> beside = busy(r);
    const auto over = [&] {   // whether a reply beside the read has ended since it was planned
        const std::vector<int> now = busy(r);
        const bool any = std::any_of(beside.begin(), beside.end(), [&](int s) { return std::find(now.begin(), now.end(), s) == now.end(); });
        beside = now;
        return any;
    };
    const Reading to_slot = reading();
    int kept = 0;   // the rows before the mark that is still on the card
    const auto hand_over = [&] {
        if (kept > 0 && !r.mark(std::exchange(kept, 0), [&](uint8_t* host) { return path.read_mark(host); })) err = "the state inside the read was not kept";
        return err.empty();
    };
    size_t next = 0;
    for (int i = 0, at = 0; i < passes; ++i) {
        const int to = from + (int) ((int64_t) (r.n_tokens - from) * (i + 1) / passes);
        const PromptPart part{&to_slot.st, r.tokens + at, to - at, r.pos + at, r.pos + at > 0 && st_.mtp_next == r.pos + at - 1};
        PromptPass p;
        p.parts = &part;
        p.embeddings = embeddings ? embeddings + (size_t) at * g_.n_embd : nullptr;
        p.rows = part.rows;
        p.chunks = (p.rows + R - 1) / R;
        p.follows = i + 1 < passes;
        for (; next < r.marks.size() && r.marks[next] <= to; ++next)
            if (r.marks[next] > at) p.mark = path.mark_at(p.rows, p.chunks, r.marks[next] - at);
        p.step = [&](double share, bool waiting) {
            if (r.live) r.live(at + (int) (share * p.rows));
            const model::Beside b = between(r.between, st_.id, (at + share * p.rows) / r.n_tokens, waiting, err);
            return r.stop && r.stop() ? model::Beside::failed : b;
        };
        if (p.mark && !hand_over()) return false;   // its state takes the place of the last mark's
        if (!path.pass(p, stopped, err) || !err.empty()) return false;
        if (!hand_over()) return false;
        if (stopped) return true;
        if (p.mark) kept = at + p.mark;
        at = to;
        read_up_to(r.pos + at);
        if (r.progress && p.follows) r.progress(at);
        if (p.follows && r.pause && r.pause(at)) break;
        if (p.follows && over() && path.short_of(r.n_tokens - at)) {   // what the reply held makes longer passes
            if (!hand_over() || !plan(at)) return false;
            spread(at);
            i = -1;
        }
    }
    return hand_over();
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
    const auto plan = [&](int at) {   // from the request's row `at` on
        const int left = r.n_tokens - at, all = rows - at;
        if (at > 0 && !win_.prompt().end(err)) return false;
        if (!win_.make_way({st_.id}, left, all, end, busy(r), err) || !win_.bring(st_.id, r.pos + at, all, err) ||
            (r.between && !win_.ahead(st_.id, kBeside + all / kBesideShare, err)) || !win_.prompt().begin(left, end, room, err)) return false;
        if (!win_.prompt().follow()) err = "the prompt's stream failed";
        else if (!room && at > 0) err = "no room to go on with a read";
        return err.empty();
    };
    if (room && (!settle(r.pos, err) || !plan(0))) return fail(err);
    if (!(room ? read_passes(r, embeddings, plan, stopped, err) : read_windows(r, embeddings, stopped, err))) return fail(err);
    if (cudaStreamSynchronize(win_.stream()) != cudaSuccess || !win_.prompt().wait()) return fail("the prompt failed");
    if (m_.experts().failed(err)) return fail(err);
    if (!r.more && !win_.prompt().end(err)) return fail(err);
    st_.stale = stopped;
    return {};
}

model::Result Session::read_joint(Session* const* s, const model::PrefillRequest* r, int n) {
    const model::Result apart{model::Status::NotImplemented, "mistral5: the prompts do not fit in one read"};
    const Mistral5Model& m = s[0]->m_;
    Windows& win = s[0]->win_;
    PromptPath& path = win.prompt();
    std::string err;
    int rows = 0;
    int64_t last = 0;
    if (n > PromptPath::kMaxParts) return apart;
    for (int i = 0; i < n; ++i) {
        const int64_t end = r[i].pos + r[i].n_tokens;
        if (r[i].n_tokens < 1 || r[i].n_tokens > PromptPath::kMaxChosen - rows || end > m.context() || (s[i]->st_.stale && r[i].pos > 0)) return apart;
        rows += r[i].n_tokens;
        last = std::max(last, end);
    }
    if (rows < kPassFrom) return apart;
    if (!m.place_experts(err) || (r[0].between && !win.ahead(kNoReader, kBeside, err))) return fail(err);
    for (int i = 0; i < n; ++i)
        if (!win.hold(s[i]->st_.id, r[i].pos + r[i].n_tokens, err)) return fail(err);
    std::vector<int> readers;
    for (int i = 0; i < n; ++i) readers.push_back(s[i]->st_.id);
    if (!win.make_way(readers, rows, rows, last, busy(r[0]), err)) return fail(err);
    for (int i = 0; i < n; ++i)
        if (!s[i]->settle(r[i].pos, err) || !win.bring(s[i]->st_.id, r[i].pos, r[i].n_tokens, err)) return fail(err);
    bool room = false;
    if (!path.begin(rows, last, room, err)) return fail(err);
    if (!room || path.pass_chunks() > 1) return path.end(err) ? apart : fail(err);
    if (!path.follow()) return fail("the prompt's stream failed");
    std::vector<Reading> to;
    std::vector<PromptPart> parts;
    for (int i = 0; i < n; ++i) to.push_back(s[i]->reading());
    for (int i = 0; i < n; ++i) {
        Session& o = *s[i];
        if (m.mtp()) win.vocab().note(r[i].tokens, r[i].n_tokens);
        parts.push_back({&to[(size_t) i].st, r[i].tokens, r[i].n_tokens, r[i].pos, r[i].pos > 0 && o.st_.mtp_next == r[i].pos - 1});
        o.st_.stale = true;   // until the rows are in
        o.head_rows_ = 0;
    }
    PromptPass p;
    p.parts = parts.data();
    p.n_parts = n;
    p.rows = rows;
    p.step = [&](double share, bool waiting) {
        if (r[0].live) r[0].live((int) (share * rows));
        const model::Beside b = s[0]->between(r[0].between, kNoReader, share, waiting, err);
        return r[0].stop && r[0].stop() ? model::Beside::failed : b;
    };
    bool stopped = false;
    if (!path.pass(p, stopped, err) || !err.empty()) return fail(err);
    if (cudaStreamSynchronize(win.stream()) != cudaSuccess || !path.wait()) return fail("the prompts failed");
    if (m.experts().failed(err) || !path.end(err)) return fail(err);
    if (stopped) return fail("the read was stopped");
    for (int i = 0; i < n; ++i) {
        s[i]->read_up_to(r[i].pos + r[i].n_tokens);
        s[i]->st_.stale = false;
    }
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
