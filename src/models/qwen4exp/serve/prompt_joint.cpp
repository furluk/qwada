// src/models/qwen4exp/serve/prompt_joint.cpp - several slots' prompts read as one chunk.
#include "qwada/models/qwen4exp/shared_names.hpp"
#include "qfn_request.hpp"

namespace qwada::models::qwen4exp::serve {

using qwada::prefill::Prefill;

int64_t QfnRuntime::joint_rows() const {
    if (!slot0_is_solo || o.batch < 2 || o.prompt_cache <= 0 || o.read_beside || multi_gpu || piped || !stages.empty() ||
        peer.valid() || !xpeers.empty() || qwada::kernels::cvec().loaded() || ((mtp_on || dflash2) && main_store() <= 0))
        return 0;
    // What prompts share is the copies of the experts outside the cache.  Where the cache holds most of them a read
    // costs by its tokens, and the earlier prompts would only wait for the later ones.
    return xcache.full_slots() * 2 < g.n_layers * g.n_expert ? Prefill::kJointRows : 0;
}

bool QfnRequest::read_joint(const std::vector<JointPart>& parts, bool& ran, std::string& e) {
    ran = false;
    int64_t total = 0;
    for (const JointPart& p : parts) total += p.to - p.from;
    if (!prompt_begin()) { e = "an adaptive refill failed"; return false; }
    if (!lend(total, e)) return false;
    bool ok = true;
    if (total <= runtime_.sp.chunk()) {
        std::vector<Prefill::Part> views;
        for (const JointPart& p : parts) {
            qwada::core::SessionState* s = &runtime_.ss;
            if (p.slot > 0) runtime_.make_view(*(s = &runtime_.rviews[(size_t) p.slot]), p.slot);
            runtime_.kv_hold(*s, p.from, (int64_t) p.ids.size());
            views.push_back({s, p.ids.data() + p.from, p.to - p.from, p.from, p.slot > 0 ? p.slot : -1});
        }
        runtime_.sp.on_part = [&](size_t i, const float* R_rows, std::string& pe) -> bool {
            if (!runtime_.mtp_on) return true;
            const JointPart& p = parts[i];
            const std::vector<int32_t> next(p.ids.begin() + (std::ptrdiff_t) p.from + 1, p.ids.begin() + (std::ptrdiff_t) p.to + 1);
            auto& mtp = runtime_.mtp;
            if (!mtp.use_store(p.slot > 0 ? p.slot : mtp.main_store(), pe)) return false;
            mtp.set_prompt_len((int64_t) p.ids.size());
            const bool batched = runtime_.sp.draft_kv(mtp, R_rows, next.data(), (int64_t) next.size(), p.from, pe);
            return pe.empty() && (batched || mtp.prefill_cur(R_rows, next.data(), (int64_t) next.size(), p.from, pe));
        };
        const bool pool = !runtime_.o.no_pool;   // no window runs meanwhile, so the pool takes its share of the experts
        if (pool) { runtime_.sp.set_cpu_pool(&runtime_.pool); runtime_.sp.set_cpu_share(runtime_.o.prefill_cpu_share); }
        ran = true;
        ok = runtime_.sp.run_joint(views, e);
        if (pool) runtime_.sp.set_cpu_pool(nullptr);
        runtime_.sp.on_part = nullptr;
        if (runtime_.mtp_on && !runtime_.mtp.use_main(e)) ok = false;
        for (const JointPart& p : parts)
            if (p.slot > 0) {
                qwada::core::SessionState& t = *runtime_.bslot_ss[0][(size_t) p.slot];
                const qwada::core::SessionState& v = runtime_.rviews[(size_t) p.slot];
                t.ple_prev[0] = v.ple_prev[0];
                t.ple_prev[1] = v.ple_prev[1];
                t.ple_token = v.ple_token;
            }
    }
    std::string re;
    if (!refill(re)) { e = "refilling a lent slot failed: " + re; return false; }
    return ok;
}

Flow QfnRuntime::read_joint(std::vector<qwada::program::serve::JointRead>& reads) {
    const auto t0 = Clock::now();
    std::vector<QfnRequest::JointPart> parts;
    std::vector<size_t> from;   // each part's entry in `reads`
    int64_t total = 0;
    // The solo session's comes last: the others' drafts pass through its drafter state.
    for (const bool solo : {false, true})
        for (size_t i = 0; i < reads.size(); ++i) {
            if ((reads[i].slot == 0) != solo) continue;
            admit_slot = reads[i].slot;
            admit_max_new = 1;
            line = "GEN 1 " + reads[i].ids;
            QfnRequest request(*this);
            const Flow flow = request.hold();
            admit_slot = -1;
            if (flow == Flow::error) return flow;
            if (flow != Flow::proceed) continue;
            // up to the turn's end, for its checkpoint, when the slots' windows can read the few tokens after it
            const int64_t last = (int64_t) request.prompt().size() - 1, turn = request.turn_end();
            const int64_t to = turn > 0 && last - turn <= o.short_read && batch_spec ? turn : last;
            const int64_t fresh = to - request.resumed();
            if (fresh <= 0 || total + fresh > joint_rows()) continue;
            total += fresh;
            parts.push_back({reads[i].slot, request.prompt(), request.resumed(), to});
            from.push_back(i);
        }
    for (size_t i = parts.size(); i-- > 0;) {   // a later prompt's room may have taken an earlier one's spare cells
        const qwada::core::SessionState& s = parts[i].slot > 0 ? *bslot_ss[0][(size_t) parts[i].slot] : ss;
        const int64_t cells = qwada::core::session_kv_cells(s), upto = (int64_t) parts[i].ids.size();
        // (a streamed conversation longer than its pool is read alone, from the host copy)
        if ((cells >= 0 && cells < upto) || keys_in_ram.contains(s.qsa_states) || !qwada::core::session_kv_bring_home(s, g, upto)) {
            total -= parts[i].to - parts[i].from;
            parts.erase(parts.begin() + (std::ptrdiff_t) i);
            from.erase(from.begin() + (std::ptrdiff_t) i);
        }
    }
    if (parts.size() < 2) return Flow::next;
    const auto t1 = Clock::now();
    qwada::core::progress_at("reading several prompts together, tokens", total);
    bool ran = false;
    err.clear();
    QfnRequest reader(*this);
    const bool ok = reader.read_joint(parts, ran, err);
    const bool stopped = !ok && (stop_req.load() || stdin_lost.load() || ram_stop.load());
    for (size_t i = 0; ran && i < parts.size(); ++i) {   // a read cut short leaves its sessions in between
        const std::vector<int64_t>& ids = parts[i].ids;
        std::vector<int32_t> held(ids.begin(), ids.begin() + (std::ptrdiff_t) parts[i].to);
        if (ok) {
            reads[from[i]].resume = parts[i].from;
            reads[from[i]].upto = (int64_t) held.size();
        }
        if (parts[i].slot == 0) {
            live = std::move(held);
            live_ok = ok;
            solo_idle_busy = busy_now();
        } else {
            BSlot& sl = bs[(size_t) parts[i].slot];
            sl.ids = std::move(held);
            sl.cached = ok;
            sl.idle_busy = busy_now();
        }
        if (!ok || parts[i].to == (int64_t) ids.size() - 1) continue;
        // the conversation's next turn continues from here
        const int b = parts[i].slot;
        cur = ids;
        req_imgs.clear();
        rsp = b > 0 ? &*bslot_ss[0][(size_t) b] : &ss;
        if (b > 0) checks.swap(bs[(size_t) b].checks);
        const bool saved = checkpoint_at(parts[i].to, nullptr, true, ConvCheckpoint::kTurnEnd, b > 0 ? b : -1);
        if (b > 0) checks.swap(bs[(size_t) b].checks);
        rsp = &ss;
        if (!saved) {
            std::printf("ERR saving a conversation checkpoint failed%s\n", ckpt_why.c_str());
            return Flow::error;
        }
    }
    if (!ok && !stopped) {
        qwada::log::error("qwada serve", "%s", err.c_str());
        std::printf("ERR %s\n", err.c_str());
        return Flow::error;
    }
    if (ran && ok)
        qwada::log::info("qwada batch", "%zu prompts read together: %lld tokens in %.0f ms, after %.0f ms to restore them",
                         parts.size(), (long long) total, std::chrono::duration<double, std::milli>(Clock::now() - t1).count(),
                         std::chrono::duration<double, std::milli>(t1 - t0).count());
    return Flow::next;
}

}  // namespace qwada::models::qwen4exp::serve
