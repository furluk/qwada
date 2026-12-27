// src/models/mistral5/session_prompt.cpp - a session's reads: long ones in passes of the prompt path, short ones as decode
// windows.
#include "models/mistral5/session.hpp"

#include <algorithm>

namespace qwada::models::mistral5 {

namespace {
constexpr int kReportRows = 512;   // rows read as windows between two progress reports
constexpr int kPassFrom = 33;      // rows from which a pass beats windows
}  // namespace

// The rows in passes, spread evenly.
bool Session::read_passes(const model::PrefillRequest& r, bool& stopped, std::string& err) {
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
        p.rows = to - at;
        p.chunks = (p.rows + R - 1) / R;
        p.pos = r.pos + at;
        p.before = p.pos > 0 && st_.mtp_next == p.pos - 1;
        p.follows = i + 1 < passes;
        p.step = [&](double share) {
            if (r.live) r.live(at + (int) (share * p.rows));
            return !(r.stop && r.stop());
        };
        if (!path.pass(p, st, stopped, err)) return false;
        if (stopped) return true;
        at = to;
        st_.mtp_next = m_.mtp() ? r.pos + at - 1 : 0;
        st_.win_pos = r.pos + at;
        st_.win_rows = 0;
        if (r.progress && p.follows) r.progress(at);
    }
    return true;
}

bool Session::read_windows(const model::PrefillRequest& r, bool& stopped, std::string& err) {
    int reported = 0;
    for (int t0 = 0; t0 < r.n_tokens; t0 += kRows) {
        if (r.stop && r.stop()) return stopped = true;
        const int n = std::min(kRows, r.n_tokens - t0);
        const Lane lane{&st_, r.tokens + t0, n, r.pos + t0};
        if (!win_.settle(&lane, 1, err) || !win_.forward(&lane, 1, 0, err)) return false;
        if (r.live) r.live(t0);
        if (r.progress && t0 + n - reported >= kReportRows) r.progress(reported = t0 + n);
    }
    return true;
}

model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    std::string err;
    if (r.n_tokens < 1) return {};
    if (st_.stale && r.pos > 0) return fail("a failed call left the conversation's state unknown: start it over");
    if (r.pos + r.n_tokens > m_.context()) return fail("the prompt runs past --max-context");
    if (!m_.place_experts(err)) return fail(err);
    if (m_.mtp()) win_.vocab().note(r.tokens, r.n_tokens);
    st_.stale = true;   // until the rows are in: a stopped read leaves it set, nothing continues from there
    head_rows_ = 0;
    bool room = r.n_tokens >= kPassFrom, stopped = false;
    if (room && (!settle(r.pos, err) || !win_.prompt().begin(std::max(r.n_tokens, r.total_tokens), room, err))) return fail(err);
    if (!(room ? read_passes(r, stopped, err) : read_windows(r, stopped, err))) return fail(err);
    if (cudaStreamSynchronize(win_.stream()) != cudaSuccess) return fail("the prompt failed");
    if (m_.experts().failed(err)) return fail(err);
    if (!r.more && !win_.prompt().end(err)) return fail(err);
    st_.stale = stopped;
    return {};
}

void Session::end_prompt() {
    std::string err;
    if (!win_.prompt().end(err)) st_.stale = true;
}

}  // namespace qwada::models::mistral5
