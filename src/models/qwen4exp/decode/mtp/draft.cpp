#include "common.hpp"
#include "qwada/core/spin_wait.hpp"

#include <cstring>

namespace qwada::core {

using namespace mtp_detail;

namespace {
// A draft slot (h_out_): read once, its token and probability come from the same store
uint64_t slot_at(const uint64_t* h, int j) { return ((const volatile uint64_t*) h)[j]; }
int32_t slot_token(uint64_t s) { return (int32_t) (uint32_t) s; }
float slot_prob(uint64_t s) {
    const uint32_t b = (uint32_t) (s >> 32);
    float p;
    std::memcpy(&p, &b, sizeof p);
    return p;
}
constexpr uint64_t kSlotEmpty = 0xffffffffull;   // token -1

// The per-layer rows the window needs if it takes `tok` after `prev`
void prefetch_rows(SessionState& ss, int32_t* prev, int32_t tok) {
    if (tok < 0) return;
    uint32_t rows16[qwada::kernels::PLE_N_HEADS];
    qwada::kernels::ngram_rows(&tok, prev, 1, ss.ple.consts, rows16);
    prev[0] = prev[1];
    prev[1] = tok;
    ss.ple.table->prefetch_rows(rows16);
}
}  // namespace

// The K/V range, the context rows and the head tier of a round over T rows
void MtpDrafter::prepare_round(int T, const int32_t* tokens, int64_t p, int a) {
    note_cells(p, p + T + max_t_ + 1);
    if (n_xcap_ > 0) {   // the window's committed picks (rows 0..a) may hold names the subset lacks
        for (int t = 0; t <= a; ++t) ctx_note(tokens[t]);
        ctx_flush(cs_);
    }
    if (tier2_.empty()) return;
    // every row for a while after a token only the added rows hold
    for (int t = 0; t < T; ++t)
        if (tokens[t] >= 0 && tokens[t] < (int32_t) tier2_.size() && tier2_[(size_t) tokens[t]]) tier2_recent_ = 32;
    tier_ = tier2_recent_ > 0 ? 1 : 0;
    if (tier2_recent_ > 0) --tier2_recent_;
}

void MtpDrafter::write_round(const RoundInputs& in, int T, const int32_t* tokens, int64_t p, int a, int steps) const {
    const int64_t NH = g_->n_head;
    auto put = [&](int row, int64_t cell) {
        in.step[row * 4 + 0] = (int32_t) cell;
        in.step[row * 4 + 1] = (int32_t) (cell + 1);
        in.step[row * 4 + 2] = (int32_t) ((cell + 1) / 4);
        in.step[row * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) in.pos[row * NH + h] = (int32_t) cell;
    };
    for (int t = 0; t < T; ++t) {
        in.tok[t] = tokens[t];
        put(t, p + t);
    }
    put(2 * max_t_ - 1, p + a);   // draft 0's cell
    for (int j = 1; j < steps; ++j) put(max_t_ + j - 1, p + a + j);
    for (int j = 0; j < steps; ++j) ((volatile uint64_t*) in.out)[j] = kSlotEmpty;
    in.row[0] = a;
    in.row[1] = 0;
    // entry 2 is reserved: the row layout is fixed by the graphs that copy it
    const float cum_th = cum_th_ >= 0.0f ? cum_th_ : draft_cum_base();
    std::memcpy(&in.row[3], &cum_th, sizeof(float));   // the window's threshold, read by the conditional graph
}

bool MtpDrafter::launch_first(int k, int id, const float* R_rows, int T, const int32_t* tokens, int64_t p, int a,
                              std::string& err) {
    if (k < 0 || k >= (int) first_.size() || max_drafts_ != 1 || T < 1 || T > std::min(max_t_, qwada::kernels::kVerifyMaxT) ||
        a < 0 || a >= T) {
        err = "mtp: first draft arguments out of range";
        return false;
    }
    if (!flush(id, err) || !use_store(id, err)) return false;
    const OnDevice on_device(device_);
    prepare_round(T, tokens, p, a);
    if (!capture_round(T, err)) return false;
    First& f = first_[(size_t) k];
    write_round(f.host, T, tokens, p, a, 1);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    // the round reads the shared inputs, so each sequence's reach them on the stream
    const qwada::kernels::CopyRange in[] = {
        {(void*) window_R_, R_rows, (int64_t) ((size_t) T * (size_t) (g_->hc * g_->n_embd) * sizeof(float))},
        {m_tok_, f.dev.tok, (int64_t) tok_bytes_},
        {m_step_, f.dev.step, (int64_t) step_bytes_},
        {m_pos_, f.dev.pos, (int64_t) pos_bytes_},
        {m_row_, f.dev.row, 16}};
    qwada::kernels::copy_ranges(in, 5, cs_);
    cs_busy_ = true;
    if (cudaGraphLaunch(round_exec_[tier_][T], cs_) != cudaSuccess) {
        err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const qwada::kernels::CopyRange out[] = {{f.head, sample_, (int64_t) (g_->n_embd * sizeof(float))}, {f.dev.out, m_out_, 16}};
    qwada::kernels::copy_ranges(out, 2, cs_);
    (void) cudaStreamQuery(cs_);
    f.ple = ple_ss_ ? ple_ss_ : ss_;
    if (f.ple != nullptr && f.ple->ple.ready() && f.ple->ple.table != nullptr) {
        std::copy_n(f.ple->ple_prev, 2, f.ple_prev);
        prefetch_rows(*f.ple, f.ple_prev, tokens[a]);
    } else {
        f.ple = nullptr;
    }
    ++rounds;
    return true;
}

bool MtpDrafter::collect_first(int k, int32_t& draft, float& prob, std::string& err) {
    First& f = first_[(size_t) k];
    uint32_t spins = 0;
    SpinWait spin;
    while (slot_token(slot_at(f.host.out, 0)) < 0) {
        spin();
        if ((++spins & (spin.yielding() ? 63u : 1023u)) == 0 && cudaStreamQuery(cs_) != cudaErrorNotReady) break;
    }
    const uint64_t s = slot_at(f.host.out, 0);
    draft = slot_token(s);
    prob = slot_prob(s);
    if (draft < 0) {
        err = std::string("mtp draft: ") + cudaGetErrorString(cudaStreamSynchronize(cs_));
        return false;
    }
    if (f.ple != nullptr && draft_keep(&prob, 0, cum_th_ >= 0.0f ? cum_th_ : draft_cum_base())) prefetch_rows(*f.ple, f.ple_prev, draft);
    return true;
}

bool MtpDrafter::draft(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
                       float* probs, int* n_drafts) {
    if (relay_src_ != nullptr && T >= 1 && T <= max_t_) {
        const OnDevice on_device(device_);
        if (cudaMemcpyAsync(own_R_, relay_src_, (size_t) T * (size_t) (g_->hc * g_->n_embd) * sizeof(float),
                            cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
            err = "mtp: relaying the window rows failed";
            return false;
        }
    }
    return draft_rows(T, tokens, p, a, drafts, err, probs, n_drafts);
}

bool MtpDrafter::draft_rows(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
                            float* probs, int* n_drafts) {
    const OnDevice on_device(device_);
    if (T < 1 || T > std::min(max_t_, qwada::kernels::kVerifyMaxT) || a < 0 || a >= T) {
        err = "mtp: draft arguments out of range";
        return false;
    }
    prepare_round(T, tokens, p, a);
    const int max_steps = std::min(max_t_ - 1, max_drafts_);
    // the chain in one graph (falls back to the graphs below for good if it cannot be built)
    const bool cond = !cond_off_ && max_steps > 1 && capture_cond(T, max_steps);
    if (!cond) {
        if (!capture_round(T, err)) return false;
        for (int j = 1; j < max_steps; ++j)
            if (!capture_step(j, err)) return false;
    }
    const Clock::time_point t0 = Clock::now();
    if (cs_busy_) {
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        cs_busy_ = false;
    }
    const float cum_th = cum_th_ >= 0.0f ? cum_th_ : draft_cum_base();
    write_round({h_tok_, h_step_, h_pos_, h_row_, (uint64_t*) h_out_}, T, tokens, p, a, max_steps);
    std::atomic_thread_fence(std::memory_order_seq_cst);

    SessionState* const pss = ple_ss_ ? ple_ss_ : ss_;
    const bool do_ple = pss != nullptr && pss->ple.ready() && pss->ple.table != nullptr;
    int32_t ple_prev[2] = {do_ple ? pss->ple_prev[0] : 0, do_ple ? pss->ple_prev[1] : 0};
    auto prefetch_ple = [&](int32_t tok) { if (do_ple) prefetch_rows(*pss, ple_prev, tok); };

    int n = 0;
    if (max_steps > 0) {
        decode_gaps().mark(6);
        const cudaGraphExec_t first = cond ? cond_exec_[tier_][T] : round_exec_[tier_][T];
        decode_events().record(DecodeEvents::kDraftPre, cs_);
        if (cudaGraphLaunch(first, cs_) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        decode_events().record(DecodeEvents::kDraftPost, cs_);
        (void) cudaStreamQuery(cs_);
        decode_gaps().mark(7);
        run_launch_hook();
        prefetch_ple(tokens[a]);
        auto wait_step = [&](int j) {
            uint32_t spins = 0;
            SpinWait spin;
            while (slot_token(slot_at(h_out_, j)) < 0) {
                spin();
                // the stream is the fallback when the graph ends without writing the step: query it more often
                // once the wait yields, since each check then takes a scheduler round trip
                if ((++spins & (spin.yielding() ? 63u : 1023u)) == 0 && cudaStreamQuery(cs_) != cudaErrorNotReady) break;
            }
        };
        wait_step(0);
        // every draft arrived: the graph's kernels are done, only its skipped steps' conditional nodes remain
        const uint64_t s0 = slot_at(h_out_, 0);
        bool arrived = cond && slot_token(s0) >= 0;
        drafts[0] = slot_token(s0);
        float pr[kMtpChainMax];
        float pj = slot_prob(s0);
        pr[0] = pj;
        if (probs) probs[0] = pj;
        n = 1;
        const float host_th = host_th_ >= 0.0f ? host_th_ : cum_th;
        chain_steps_ = max_steps;
        for (int j = 1; j < max_steps && draft_keep(pr, j - 1, host_th); ++j) {
            if (!cond) {   // the conditional graph runs step j on the device by the same comparison
                if (cudaGraphLaunch(step_exec_[tier_][j], cs_) != cudaSuccess) {
                    cs_busy_ = true;
                    err = std::string("mtp draft step: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                (void) cudaStreamQuery(cs_);
            }
            prefetch_ple(drafts[j - 1]);
            wait_step(j);
            const uint64_t sj = slot_at(h_out_, j);
            if (cond && slot_token(sj) < 0) {   // the graph ended without it: the sync says why
                arrived = false;
                break;
            }
            drafts[j] = slot_token(sj);
            pj = slot_prob(sj);
            pr[j] = pj;
            if (probs) probs[j] = pj;
            ++n;
        }
        // the last draft is a window row only when it passed the cutoff; a row nobody needs would make the window's
        // PLE collect wait for its SSD read
        if (draft_keep(pr, n - 1, host_th)) prefetch_ple(drafts[n - 1]);
        decode_gaps().mark(8);
        // the skipped steps' nodes finish beside the next window; the profile stamps and the logits copy need the end
        const bool sync = !arrived || gstamp_ != nullptr || diag_ != nullptr;
        if (sync) {
            if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            cs_busy_ = false;
        } else {
            cs_busy_ = true;
        }
    }
    run_launch_hook();   // no graph ran: the hook still runs, once
    for (int j = n; j < max_t_ - 1; ++j) { drafts[j] = 0; if (probs) probs[j] = 0.0f; }
    if (n_drafts) *n_drafts = n;
    decode_gaps().mark(9);
    if (gstamp_ != nullptr) {   // --profile: the GPU's idle time before the round and the draft's span
        unsigned long long st[2] = {0, 0};
        cudaMemcpy(st, gstamp_, 16, cudaMemcpyDeviceToHost);
        DecodeGaps& dg = decode_gaps();
        if (dg.verify_end != 0 && st[0] > dg.verify_end && st[1] > st[0]) {
            dg.v2d += (double) (st[0] - dg.verify_end);
            dg.draft_gpu += (double) (st[1] - st[0]);
            ++dg.n_v2d;
        }
        dg.draft_end = st[1];
    }
    decode_gaps().mark(10);
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

// The drafts the device made past the ones draft() waited for: its conditional graph runs the chain on while the host
// does other work.  Those that have arrived are taken; the host never waits here, because a window on this card may be
// holding its SMs until the host serves its rings, and the chain's kernels would wait behind it.
cudaEvent_t MtpDrafter::done_event() {
    const OnDevice on_device(device_);
    if (ev_done_ == nullptr && cudaEventCreateWithFlags(&ev_done_, cudaEventDisableTiming) != cudaSuccess) return nullptr;
    cudaEventRecord(ev_done_, cs_);
    return ev_done_;
}

int MtpDrafter::draft_more(int have, int32_t* drafts, float* probs) {
    int n = have;
    for (; n < chain_steps_ && n < kMtpChainMax; ++n) {
        const uint64_t s = slot_at(h_out_, n);
        if (slot_token(s) < 0) break;
        drafts[n] = slot_token(s);
        if (probs) probs[n] = slot_prob(s);
    }
    return n;
}

bool MtpDrafter::stage_rows(const float* R_rows, int n, const float** staged, std::string& err) {
    *staged = R_rows;
    if (relay_ == nullptr) return true;
    if (n < 1 || n > kRelayRows) { err = "mtp: staging rows out of range"; return false; }
    const OnDevice on_device(device_);
    if (cudaMemcpyAsync(relay_, R_rows, (size_t) n * (size_t) (g_->hc * g_->n_embd) * sizeof(float),
                        cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
        cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = "mtp: staging the window rows failed";
        return false;
    }
    *staged = relay_;
    return true;
}

bool MtpDrafter::draft_from(const float* R_rows, int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts,
                            std::string& err, float* probs, int* n_drafts) {
    if (R_rows != window_R_) {
        const OnDevice on_device(device_);
        if (cudaMemcpyAsync((void*) window_R_, R_rows, (size_t) T * (size_t) (g_->hc * g_->n_embd) * sizeof(float),
                            cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
            err = "mtp: staging the window rows failed";
            return false;
        }
    }
    return draft_rows(T, tokens, p, a, drafts, err, probs, n_drafts);
}

bool MtpDrafter::draft_first(int T, const float* R_row, int32_t token, int64_t cell, int32_t* drafts, std::string& err,
                             float* probs, int* n_drafts) {
    const OnDevice on_device(device_);
    // row 0 is the real pair; rows 1.. repeat it and only write cells the next round overwrites
    const int64_t HCN = g_->hc * g_->n_embd;
    for (int t = 0; t < T; ++t)
        if (cudaMemcpy((void*) (window_R_ + (size_t) t * HCN), R_row, (size_t) HCN * sizeof(float),
                       cudaMemcpyDeviceToDevice) != cudaSuccess) {
            err = "mtp: staging the first residual failed";
            return false;
        }
    std::vector<int32_t> toks((size_t) T, token);
    return draft_rows(T, toks.data(), cell, 0, drafts, err, probs, n_drafts);
}


}  // namespace qwada::core
