// src/models/mistral5/prompt_blocks.cpp - see prompt.hpp: a pass and its blocks.
#include "models/mistral5/bump.hpp"
#include "models/mistral5/kernels/fused_products.hpp"
#include "models/mistral5/prompt.hpp"
#include "qwada/kernels/elementwise.hpp"
#include "qwada/kernels/router.hpp"
#include "qwada/kernels/row_norm.hpp"
#include "qwada/prefill/moe_mxfp4.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <thread>

namespace qwada::models::mistral5 {
namespace bk = qwada::kernels;
namespace mx = qwada::prefill::mxfp4;

static_assert(PromptPath::kMarkRows == kGdpTailRows);

// The scan of the chunk's rows, in two parts where the state between them is kept.
void PromptPath::gdp_scan_marked(const Chunk& c, int layer, const float* conv, float* ab, int64_t ld_ab, float* state, float* out) {
    const GdpShape& s = g_.gdp;
    const size_t m = (size_t) c.mark;
    gdp_scan_prompt(conv, ab, ld_ab, state, state, m ? c.mark : c.rows, s, out, st_);
    if (!m) return;
    keep(mark_ + (size_t) layer * state_floats(), state, state_floats());
    gdp_scan_prompt(conv + m * s.conv_cols(), ab + m * ld_ab, ld_ab, state, state, c.rows - c.mark, s, out + m * s.out_cols(), st_);
}

void PromptPath::gdp(const BlockWeights& b, const Chunk& c) {
    GdpBuf w;
    Bump a{scratch_, 0};
    lay(w, a, R_);
    const GdpShape& s = g_.gdp;
    const int64_t cc = s.conv_cols(), P = b.gdp.in.rows, lab = gdp_prompt_ab_cols(s);
    const Halves x = halves(xa_);
    product(b.gdp.ab, x, c.rows, w.ab, lab);
    float* kept_history = c.mark ? mark_ + (size_t) g_.gdp_layers() * state_floats() + (size_t) b.state * history_floats() : nullptr;
    const auto state = [&](const Run& r) { return r.st->gs + (size_t) b.state * s.heads * kGdpV * kGdpK; };
    if (c.runs.size() == 1) {
        const Run& r = c.runs[0];
        float* hist = r.st->gconv + (size_t) b.state * (s.conv - 1) * cc;
        float *gate = w.proj, *tails = w.proj + (size_t) c.rows * s.out_cols();   // in the room of the raw product
        if (gdp_in_product(widened(b.gdp.in), b.gdp.in.K, x.hi, c.rows, s, b.gdp.conv, hist, tails, w.conv, gate, st_)) {
            gdp_rates(w.ab, lab, b.gdp.a_log, b.gdp.dt_bias, c.rows, s, st_);
            if (c.mark) keep(kept_history, tails + (size_t) (c.mark / kGdpTailRows - 1) * history_floats(), history_floats());
            gdp_scan_marked(c, b.state, w.conv, w.ab, lab, state(r), w.go);
            gdp_gate_norm(w.go, gate, s.out_cols(), b.gdp.norm, g_.rms_eps, c.rows, s, nullptr, nullptr, st_, w.gn);
            product(b.gdp.out, w.gn, c.rows, upd_);
            return;
        }
    }
    product(b.gdp.in, x.hi, c.rows, w.proj);
    for (const Run& r : c.runs) {
        float* gs = state(r);
        float* hist = r.st->gconv + (size_t) b.state * (s.conv - 1) * cc;
        const float* proj = w.proj + (size_t) r.at * P;
        float *conv = w.conv + (size_t) r.at * cc, *ab = w.ab + (size_t) r.at * lab;
        gdp_conv_prep(proj, P, b.gdp.conv, hist, r.rows, s, conv, nullptr, ab, lab, b.gdp.a_log, b.gdp.dt_bias, st_);
        if (c.mark) gdp_conv_commit(proj, P, 0, kept_history, 1, c.mark, s, st_);
        gdp_conv_commit(proj, P, 0, hist, 1, r.rows, s, st_);
        float* out = w.go + (size_t) r.at * s.out_cols();
        if (c.mark) gdp_scan_marked(c, b.state, conv, ab, lab, gs, out);
        else gdp_scan_prompt(conv, ab, lab, gs, gs, r.rows, s, out, st_);
    }
    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, c.rows, s, nullptr, nullptr, st_, w.gn);
    product(b.gdp.out, w.gn, c.rows, upd_);
}

void PromptPath::sdsa_products(const SdsaWeights& s, const SdsaBuf& w, const float* x, int rows, bool keys_only) {
    const int64_t n = (int64_t) rows * g_.n_embd;
    to_halves(x, {w.hi, w.lo}, n, st_);
    product(s.qkv, w.hi, rows, w.proj);
    product(s.idx_kw, {w.hi, w.lo}, rows, w.kw, s.idx_kw.rows);
    if (!keys_only) {
        bk::layernorm_rows(x, s.q_norm, s.q_norm_b, rows, g_.n_embd, g_.idx_eps, w.xln, st_);
        bk::f32_to_bf16_bulk(w.xln, w.hi, n, st_);
        product(s.idx_q, w.hi, rows, w.iq);
    }
}

// A conversation's rows of the products, from row `at` on, into its caches.
void PromptPath::sdsa_keys(const SdsaWeights& s, const SdsaCache& c, const SdsaBuf& w, int at, int rows, const int32_t* pos, bool keys_only) {
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, iq = (int64_t) at * g_.idx_heads * g_.idx_dim;
    const float* kv = w.proj + (size_t) at * s.qkv.rows + qd;
    kv_store(kv, kv + g_.head_dim, s.qkv.rows, pos, rows, c, st_);
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
    idx_prepare(w.iq + iq, w.kw + (size_t) at * s.idx_kw.rows, s.idx_kw.rows, s.k_norm, s.k_norm_b, g_.idx_eps, pos, rows,
                keys_only ? 0 : g_.idx_heads, head_scale, c, w.qf + iq, w.qw + (size_t) at * g_.idx_heads, st_);
}

void PromptPath::sdsa(const BlockWeights& b, const Chunk& c) {
    const SdsaWeights& s = b.sdsa;
    SdsaBuf w;
    Bump a{scratch_, 0};
    lay(w, a, R_);
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows;
    const float scale = 1.0f / std::sqrt((float) g_.head_dim);
    const size_t room = (size_t) (scratch_ + scratch_bytes_ - static_cast<uint8_t*>(w.select));
    sdsa_products(s, w, xa_, c.rows, false);
    for (const Run& run : c.runs) {
        const SdsaCache& cache = run.st->caches[b.state];
        const int64_t last = run.pos0 + run.rows, keys = std::min<int64_t>((last + kKeyStep - 1) / kKeyStep * kKeyStep, m_.context());
        sdsa_keys(s, cache, w, run.at, run.rows, run.pos + 1, false);
        const bool choose = keys > g_.top_k;
        const size_t r = (size_t) run.at;
        const int32_t* pos = run.pos + 1;
        if (choose)
            idx_select(w.qf + r * g_.idx_heads * g_.idx_dim, w.qw + r * g_.idx_heads, pos, run.rows, g_.idx_heads, g_.top_k, cache, keys,
                       w.sel, w.select, room, st_);
        sdsa_attend_rows(w.proj + r * ld, ld, pos, w.sel, run.rows, g_.n_head, g_.top_k, scale, cache, w.att + r * qd, st_);
    }
    bk::f32_to_bf16_bulk(w.att, w.hi, (int64_t) c.rows * qd, st_);
    product(s.out, w.hi, c.rows, upd_);
}

PromptPath::MoeBuf PromptPath::moe_buf() const {
    MoeBuf w;
    Bump a{moe_scratch_, 0};
    lay(w, a, R_);
    return w;
}

// The router's choices for the inputs xr_ and the experts' inputs, the pairs listed by expert.
void PromptPath::moe_route(const MoeWeights& mw, const MoeBuf& w, int rows) {
    const Halves x = halves(xr_);
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = g_.n_embd, ra.k = g_.n_used, ra.weight_scale = g_.routed_scale;
    product(mw.router, x, rows, w.rlog, g_.n_expert);
    bk::router_select(w.rlog, mw.bias, rows, ra, w.ids, w.rw, st_);
    product(mw.lat_down, x, rows, w.lat, g_.n_latent);
    mx::quantize_act(w.lat, rows, g_.n_latent, w.act, st_);
    mx::group(w.ids, (int64_t) rows * g_.n_used, g_.n_used, g_.n_expert, w.group, w.pair, w.tok, st_);
}

void PromptPath::moe_experts(const MoeBuf& w, const unsigned long long* blobs, int64_t pairs) {
    mx::experts({g_.n_latent, g_.n_ff_exp, g_.clamp}, blobs, g_.n_expert, pairs, w.group, w.pair, w.tok, w.act, w.hidden, w.rows, st_);
}

// The pairs' rows summed, normed and projected back into routed_.
void PromptPath::moe_sum(const MoeWeights& mw, const MoeBuf& w, int rows) {
    latent_combine(w.rows, w.rw, rows, g_.n_used, g_.n_latent, mw.lat_norm, g_.rms_eps, nullptr, {w.hi, w.lo}, st_);
    product(mw.lat_up, {w.hi, w.lo}, rows, routed_, g_.n_embd);
}

// The routed experts of the inputs xr_ into routed_, every one on the card. The pass's last chunk frees the layer's staging for
// the layer two after it.
void PromptPath::moe_ahead(const MoeWeights& mw, int rows, bool last, bool follows) {
    const MoeBuf w = moe_buf();
    moe_route(mw, w, rows);
    const int half = mw.layer & 1;
    if (stage_n_ > 0) cudaStreamWaitEvent(st_, copied_[half], 0);
    moe_experts(w, blobs_ + (size_t) mw.layer * Experts::kParts * g_.n_expert, (int64_t) rows * g_.n_used);
    if (last) {   // its counts start the grouping's tables
        mapped_copy(w.group, counts_h_ + (size_t) mw.layer * g_.n_expert, (size_t) g_.n_expert * 4, st_);
        counted_[(size_t) mw.layer] = rows;
    }
    if (stage_n_ > 0 && last) {
        cudaEventRecord(done_[half], st_);
        if (mw.layer + 2 < g_.n_moe) issue(mw.layer + 2);
        else if (follows && g_.n_moe % 2 == 0) issue(half), ahead_ = true;   // the next pass's first layers
    }
    moe_sum(mw, w, rows);
}

// The layer's likely halves into its part of guess_, before its choices are known.
void PromptPath::guess(int layer) {
    guess_at_.assign((size_t) g_.n_expert * Experts::kParts, -1);
    guessed_n_ = landed_ = 0;
    likely_.clear();
    if (guess_n_ == 0 || layer >= g_.n_moe) return;
    likely_ = m_.experts().likely(layer, guess_n_);
    guess_layer_ = layer;
    cudaStreamWaitEvent(copy_, guess_used_[layer & 1], 0);
}

// The next `more` of them, by whole batches.
void PromptPath::guess_more(int more) {
    const Experts& ex = m_.experts();
    const size_t slot = (size_t) ex.slot_bytes();
    uint8_t* to = guess_ + (size_t) (guess_layer_ & 1) * guess_n_ * slot;
    for (const int stop = std::min(guessed_n_ + more, (int) likely_.size()); guessed_n_ < stop;) {
        const int end = std::min(guessed_n_ + kGuessBatch, (int) likely_.size());
        for (int i = guessed_n_, n; i < end; i += n) {   // neighbours in RAM in one copy
            for (n = 1; i + n < end && likely_[(size_t) (i + n)] == likely_[(size_t) i] + n;) ++n;
            for (int j = i; j < i + n; ++j) guess_at_[(size_t) likely_[(size_t) j]] = j;
            cudaMemcpyAsync(to + (size_t) i * slot, ex.host(guess_layer_, 0) + (size_t) likely_[(size_t) i] * slot, (size_t) n * slot,
                            cudaMemcpyHostToDevice, copy_);
        }
        cudaEventRecord(guessed_[(size_t) (guessed_n_ / kGuessBatch)], copy_);
        guessed_n_ = end;
    }
}

// The guessed halves still on their way.
int PromptPath::guesses_due() {
    while (landed_ < guessed_n_ && cudaEventQuery(guessed_[(size_t) (landed_ / kGuessBatch)]) == cudaSuccess)
        landed_ = std::min(landed_ + kGuessBatch, guessed_n_);
    return guessed_n_ - landed_;
}

// Until the choices are on the host: more of them a few at a time, so that the copies the choices ask for find the link free.
void PromptPath::guess_on() {
    while (guessed_n_ < (int) likely_.size() && cudaEventQuery(chose_) == cudaErrorNotReady) {
        if (guesses_due() > kGuessBatch) std::this_thread::yield();
        else guess_more(kGuessBatch);
    }
}

// The routed experts of a read of one chunk, once the layer's choices (chose_) are on the host, the mixer and the MLP launched: the card's own experts, then the
// chosen ones it lacks. Those of the fewest rows go to the CPU, as many as it computes while the others are copied in.
void PromptPath::moe_chosen(const MoeWeights& mw, int rows) {
    using Clock = std::chrono::steady_clock;
    constexpr double kCpuRows = 6;   // rows of an expert the CPU computes in the time its weights take to read
    Experts& ex = m_.experts();
    const MoeBuf w = moe_buf();
    const int E = g_.n_expert, pairs = rows * g_.n_used;
    const size_t slot = (size_t) ex.slot_bytes();
    if (mw.layer == 0) guess(0);
    guess_on();
    if (cudaEventSynchronize(chose_) != cudaSuccess) throw std::runtime_error("the prompt's routing failed");
    if (float ms = 0; timed_copies_ > 0 && cudaEventElapsedTime(&ms, copy_from_, copy_to_) == cudaSuccess)
        copy_ms_ += 0.3 * ((double) ms / timed_copies_ - copy_ms_);
    timed_copies_ = 0;

    std::vector<int32_t> count((size_t) E, 0);
    std::vector<int> missing;
    for (int p = 0; p < pairs; ++p) ++count[(size_t) ids_h_[p]];
    unsigned long long* own = blobs_h_;
    std::vector<unsigned long long> at((size_t) E * Experts::kParts);   // the halves' addresses, 0 until they are to be copied in
    const uint8_t* const guesses = guess_ + (size_t) (mw.layer & 1) * guess_n_ * slot;
    const auto guessed = [&](int e, int i) { return guess_at_[(size_t) (e * Experts::kParts + i)]; };
    const auto halves_off = [&](int e) { return (at[(size_t) e] == 0) + (at[(size_t) (E + e)] == 0); };
    int off = 0;   // halves to copy
    for (int e = 0; e < E; ++e) {
        bool whole = true;
        for (int i = 0; i < Experts::kParts; ++i) {
            unsigned long long& a = at[(size_t) (i * E + e)];
            a = (unsigned long long) ex.copy(mw.layer, e, i);
            whole = whole && a;
            if (guessed(e, i) >= 0) a = (unsigned long long) (guesses + (size_t) guessed(e, i) * slot);
        }
        for (int i = 0; i < Experts::kParts; ++i) own[i * E + e] = halves_off(e) == 0 ? at[(size_t) (i * E + e)] : 0;
        if (!whole && count[(size_t) e] > 0) missing.push_back(e), off += halves_off(e);
    }
    ex.saw(mw.layer, count.data(), rows);
    // the CPU computes whole experts, best those without either half
    const auto fewer = [&](int a, int b) { return count[(size_t) a] < count[(size_t) b]; };
    std::stable_sort(missing.begin(), missing.end(), fewer);
    const auto part = std::stable_partition(missing.begin(), missing.end(), [&](int e) { return halves_off(e) == Experts::kParts; });
    const size_t none = (size_t) (part - missing.begin());
    std::vector<Experts::Share> shares;
    std::vector<int> share_of((size_t) E, -1);
    int cpu_pairs = 0;
    double work = 0;
    const int due = guesses_due();
    while (ex.has_cpu() && shares.size() < none) {
        const int e = missing[shares.size()], n = count[(size_t) e];
        const double more = std::max(1.0, n / kCpuRows);
        if (cpu_pairs + n > kCpuPairs || (work + more) * cpu_ms_ > (double) (due + off - Experts::kParts) * copy_ms_) break;
        share_of[(size_t) e] = (int) shares.size();
        shares.push_back({e, cpu_pairs, 0});
        cpu_pairs += n;
        work += more;
        off -= Experts::kParts;
    }
    missing.erase(missing.begin(), missing.begin() + (std::ptrdiff_t) shares.size());
    struct Started {   // the CPU's threads work while the copies and the card's products are launched
        Experts& ex;
        ~Started() { ex.finish(); }
    } started{ex};
    const auto t0 = Clock::now();
    if (!shares.empty()) {
        cpu_row_.resize((size_t) cpu_pairs);
        for (int p = 0; p < pairs; ++p)
            if (const int s = share_of[(size_t) ids_h_[p]]; s >= 0) {
                const int to = shares[(size_t) s].first + shares[(size_t) s].n++;
                cpu_row_[(size_t) to] = p / g_.n_used;
                cpu_pair_[to] = p;
            }
        ex.start(mw.layer, shares, cpu_row_.data(), rows, lat_h_, cpu_rows_);
    }
    // the most chosen first into slots they keep, the others through the staging
    std::stable_sort(missing.begin(), missing.end(), fewer);
    struct Half {
        int e, part;
    };
    std::vector<std::pair<Half, uint8_t*>> kept;
    bool copies = false;
    Placement::Holders holders = ex.holders(mw.layer, count.data());
    for (auto e = missing.rbegin(); e != missing.rend(); ++e) {
        bool none_left = false;
        for (int i = 0; i < Experts::kParts && !none_left; ++i) {
            unsigned long long& a = at[(size_t) (i * E + *e)];
            if (a && guessed(*e, i) < 0) continue;
            uint8_t* to = ex.claim(mw.layer, *e, i, holders);
            if (!to) {
                none_left = i == 0;
            } else if (a) {
                cudaMemcpyAsync(to, reinterpret_cast<const void*>(a), slot, cudaMemcpyDeviceToDevice, copy_);
                copies = true;
            } else {
                kept.push_back({{*e, i}, to});
                a = (unsigned long long) to;
            }
        }
        if (none_left) break;
    }
    // those the guesses completed run with the card's own; the first round's have all they lacked in slots, the others halves to
    // stage, a round's together
    std::erase_if(missing, [&](int e) { return own[e] != 0; });
    std::sort(missing.begin(), missing.end());
    std::stable_partition(missing.begin(), missing.end(), [&](int e) { return halves_off(e) == 0; });
    const auto fits = [&](size_t from, std::vector<Half>& staged) {   // the round's end
        staged.clear();
        size_t to = from;
        for (; to < missing.size() && (int) staged.size() + halves_off(missing[to]) <= stage_n_; ++to)
            for (int i = 0; i < Experts::kParts; ++i)
                if (!at[(size_t) (i * E + missing[to])]) staged.push_back({missing[to], i});
        return to;
    };

    const auto run = [&](const unsigned long long* blobs) {
        mapped_copy(blobs, round_blobs_, (size_t) E * Experts::kParts * 8, st_);
        moe_experts(w, round_blobs_, pairs);
    };
    const auto host = [&](Half h) { return ex.host(mw.layer, h.e) + (size_t) h.part * slot; };
    if (!missing.empty()) cudaEventRecord(copy_from_, copy_);
    for (const auto& [h, to] : kept) cudaMemcpyAsync(to, host(h), slot, cudaMemcpyHostToDevice, copy_);
    const auto copy_in = [&](const std::vector<Half>& staged) {
        for (size_t i = 0, n; i < staged.size(); i += n) {   // neighbours in RAM in one copy
            for (n = 1; i + n < staged.size() && host(staged[i + n]) == host(staged[i]) + n * slot;) ++n;
            cudaMemcpyAsync(staging_ + i * slot, host(staged[i]), n * slot, cudaMemcpyHostToDevice, copy_);
        }
    };
    std::vector<Half> staged;
    size_t to = fits(0, staged);
    copy_in(staged);
    if (!missing.empty()) cudaEventRecord(copy_to_, copy_), timed_copies_ = (int) (kept.size() + staged.size());
    if (copies || !missing.empty()) cudaEventRecord(copied_[0], copy_);
    if (guessed_n_ > 0) cudaStreamWaitEvent(st_, guessed_[(size_t) ((guessed_n_ - 1) / kGuessBatch)], 0);
    run(own);
    if (copies && missing.empty()) cudaStreamWaitEvent(st_, copied_[0], 0);   // a window may use the slots next
    int round = 1;
    for (size_t from = 0; from < missing.size(); ++round) {
        if (round >= kRounds) throw std::runtime_error("the prompt path's staging is too small");
        if (from > 0) {   // over the round before
            cudaEventRecord(done_[0], st_);
            cudaStreamWaitEvent(copy_, done_[0], 0);
            to = fits(from, staged);
            copy_in(staged);
            cudaEventRecord(copied_[0], copy_);
        }
        unsigned long long* blobs = blobs_h_ + (size_t) round * Experts::kParts * E;
        std::fill(blobs, blobs + Experts::kParts * E, 0ull);
        for (size_t m = from; m < to; ++m)
            for (int i = 0; i < Experts::kParts; ++i) blobs[i * E + missing[m]] = at[(size_t) (i * E + missing[m])];
        for (size_t i = 0; i < staged.size(); ++i)
            blobs[staged[i].part * E + staged[i].e] = (unsigned long long) (staging_ + i * slot);
        cudaStreamWaitEvent(st_, copied_[0], 0);
        run(blobs);
        from = to;
    }
    cudaEventRecord(guess_used_[mw.layer & 1], st_);
    guess(mw.layer + 1);
    guess_more(std::min(kGuesses / 2, rows / 8));
    if (!shares.empty()) {
        ex.finish();
        cpu_ms_ += 0.3 * (std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / work - cpu_ms_);
        moe_scatter(cpu_rows_, cpu_pair_, cpu_pairs, g_.n_latent, w.rows, st_);
    }
    moe_sum(mw, w, rows);
}

// The MLP of the inputs xr_ into upd_.
void PromptPath::mlp(const Mx8& up, const Mx8& down, int rows) {
    MlpBuf w;
    Bump a{scratch_, 0};
    lay(w, a, R_);
    const uint16_t* x = halves(xr_).hi;
    if (!relu2_product(widened(up), (int) up.rows, (int) up.K, x, rows, g_.clamp, w.h, st_)) {
        product(up, x, rows, w.v);
        relu2_bf16(w.v, w.h, (int64_t) rows * up.rows, g_.clamp, st_);
    }
    product(down, w.h, rows, upd_);
}

void PromptPath::step(const Chunk& c, const Ports* to, const float* update2, std::span<const StreamRead> reads) {
    if (!to && reads.empty()) return;
    stream_step(c.streams, to ? upd_ : nullptr, update2, to ? to->write : nullptr, to ? to->retain : nullptr, g_.max_forget, reads.data(),
                (int) reads.size(), g_.rms_eps, c.rows, g_.n_embd, st_);
}

StreamRead PromptPath::ffn_read(const BlockWeights& b, const Chunk& c) const { return {b.ffn.read, b.ffn_norm, nullptr, nullptr, {halves(c.xr).hi, nullptr}}; }

// What a block reads first, into the chunk's xr and xa.
std::vector<StreamRead> PromptPath::first_reads(const BlockWeights& b, const Chunk& c) const {
    if (b.b.kind == Kind::Mlp) return {ffn_read(b, c)};
    const bool floats = b.b.kind != Kind::Gdp;
    const StreamRead mix{b.attn.read, b.attn_norm, floats ? c.xa : nullptr, nullptr, floats ? Halves{} : halves(c.xa)};
    if (b.moe.layer < 0) return {mix};
    return {{b.moe.read, b.moe.norm, nullptr, nullptr, halves(c.xr)}, mix};
}

// Its first reads are there; its last write takes the next block's along (`next`, null at the last).
void PromptPath::block(const BlockWeights& b, const BlockWeights* next, Chunk& c, bool last, bool follows) {
    xa_ = c.xa, xr_ = c.xr;
    const std::vector<StreamRead> then = next ? first_reads(*next, c) : std::vector<StreamRead>{};
    if (b.b.kind == Kind::Mlp) {
        mlp(b.up, b.down, c.rows);
        return step(c, &b.ffn, nullptr, then);
    }
    const bool experts = b.moe.layer >= 0;
    if (experts) {
        if (chosen_) {
            const MoeBuf w = moe_buf();
            moe_route(b.moe, w, c.rows);
            mapped_copy(w.ids, ids_h_, (size_t) c.rows * g_.n_used * 4, st_);
            mapped_copy(w.lat, lat_h_, (size_t) c.rows * g_.n_latent * 4, st_);
            cudaEventRecord(chose_, st_);
        } else {
            moe_ahead(b.moe, c.rows, last, follows);
        }
    }
    if (b.b.kind == Kind::Gdp) gdp(b, c);
    else sdsa(b, c);
    if (!experts) return step(c, &b.attn, nullptr, then);
    const StreamRead ffn = ffn_read(b, c);
    step(c, &b.attn, nullptr, {&ffn, 1});
    mlp(b.moe.sh_up, b.moe.sh_down, c.rows);
    if (chosen_) moe_chosen(b.moe, c.rows);
    step(c, &b.ffn, routed_, then);
}

// The chunk's final states, and the MTP block's caches of its rows whose next token is known: each run's but the last, and the
// row before the run unless its entry is there (`before`).
void PromptPath::finish(Chunk& c) {
    if (!m_.mtp()) return;
    const int64_t E = g_.n_embd;
    const StreamRead out{m_.readout(), m_.output_norm(), upd_, nullptr};
    stream_step(c.streams, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &out, 1, g_.rms_eps, c.rows, g_.n_embd, st_);
    const MtpWeights& mt = *m_.mtp();
    SdsaBuf w;
    Bump a{scratch_, 0};
    lay(w, a, R_);
    for (const Run& r : c.runs) {   // row i: token i beside the state before it. A run's takes the place of the last one's last row
        const int from = r.before ? 0 : 1, n = r.rows - from;
        float* states = upd_ + (int64_t) r.at * E;
        if (r.before) cudaMemcpyAsync(states - E, r.st->h_last, (size_t) E * 4, cudaMemcpyDeviceToDevice, st_);
        if (n > 0) {
            embed_rows(m_.embedding(), c.tokens + r.at + from, n, g_.n_embd, xr_, st_);
            mtp_concat(xr_, states + (from - 1) * E, mt.enorm, mt.hnorm, g_.rms_eps, n, g_.n_embd, w.cat, st_);
            bk::f32_to_bf16_bulk(w.cat, w.hi, (int64_t) n * 2 * E, st_);
            product(mt.eh, w.hi, n, xr_);
            bk::rms_norm_rows(xr_, mt.attn_norm, n, g_.n_embd, g_.rms_eps, xa_, st_);
            sdsa_products(mt.sdsa, w, xa_, n, true);
            sdsa_keys(mt.sdsa, *r.st->mtp, w, 0, n, r.pos + from, true);
        }
        if (c.mark) keep(mark_ + mark_floats() - E, states + (int64_t) (c.mark - 1) * E, (size_t) E);
        cudaMemcpyAsync(r.st->h_last, states + (r.rows - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, st_);
    }
}

int PromptPath::mark_at(int rows, int chunks, int row) const {
    if (!mark_) return 0;
    for (int s = chunks; s-- > 0;) {
        const int at = (int) ((int64_t) rows * s / chunks), last = std::min(row, (int) ((int64_t) rows * (s + 1) / chunks) - 1);
        if (last >= at + kMarkRows) return at + (last - at) / kMarkRows * kMarkRows;
    }
    return 0;
}

bool PromptPath::read_mark(uint8_t* host) {
    return cudaEventSynchronize(marked_) == cudaSuccess && cudaMemcpy(host, mark_, mark_floats() * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool PromptPath::pass(const PromptPass& p, bool& stopped, std::string& err) {
    stopped = false;
    cudaEventSynchronize(staged_);
    if (p.mark && (!mark_ || p.n_parts > 1 || mark_at(p.rows, p.chunks, p.mark) != p.mark)) return err = "a prompt pass with a mark it cannot keep", false;
    if (p.chunks > S_ || p.n_parts < 1 || p.n_parts > kMaxParts || (p.n_parts > 1 && p.chunks > 1)) return err = "a prompt pass past its buffers", false;
    int32_t* h = io_h_;
    for (int s = 0, at = 0; s < p.chunks; ++s) {
        Chunk& c = chunks_[s];
        c.rows = (int) ((int64_t) p.rows * (s + 1) / p.chunks) - at;
        c.at = at;
        c.mark = p.mark > at && p.mark < at + c.rows ? p.mark - at : 0;
        if (c.rows < 1 || c.rows > R_) return err = "a prompt pass past its buffers", false;
        c.runs.clear();
        int32_t *tok = h, *pos = h + c.rows;
        for (int i = 0, row = 0; i < p.n_parts; ++i) {   // one part: the chunk's piece of it; else all of each
            const PromptPart& part = p.parts[i];
            const Run r{part.st, row, p.n_parts > 1 ? part.rows : c.rows, part.pos + at, s > 0 || part.before, c.pos + (pos - (h + c.rows))};
            std::copy_n(part.tokens + at, r.rows, tok + row);
            for (int j = 0; j <= r.rows; ++j) *pos++ = (int32_t) (r.pos0 - 1 + j);
            c.runs.push_back(r);
            row += r.rows;
        }
        cudaMemcpyAsync(c.tokens, tok, (size_t) c.rows * 4, cudaMemcpyHostToDevice, st_);
        cudaMemcpyAsync(c.pos, h + c.rows, (size_t) (pos - (h + c.rows)) * 4, cudaMemcpyHostToDevice, st_);
        h = pos;
        at += c.rows;
    }
    cudaEventRecord(staged_, st_);
    const std::vector<BlockWeights>& blocks = m_.blocks();
    const auto fresh = [&] { wide_at_.clear(), wide_used_ = 0; };
    // Until the block that recorded `e` is done, or a call for a window ends the pass.
    const auto wait = [&](cudaEvent_t e, size_t done) {
        const double share = (double) done / (double) blocks.size();
        if (st_ == windows_) {
            cudaEventSynchronize(e);
            return !p.step || p.step(share, false) != model::Beside::failed;
        }
        while (p.step) {
            const model::Beside b = p.step(share, true);
            if (b == model::Beside::failed) return false;
            if (b == model::Beside::none || cudaEventQuery(e) != cudaErrorNotReady) break;
        }
        cudaEventSynchronize(e);
        return true;
    };
    const size_t ahead = st_ == windows_ ? 2 : kAhead;
    struct Passing {
        bool& on;
        ~Passing() { on = false; }
    } passing{passing_ = true};
    try {
        for (int s = 0; s < p.chunks; ++s) {
            Chunk& c = chunks_[s];
            if (!p.embeddings) {
                embed_streams(m_.embedding(), c.tokens, c.rows, g_.n_embd, c.streams, st_);
            } else {
                cudaMemcpyAsync(c.xr, p.embeddings + (size_t) c.at * g_.n_embd, (size_t) c.rows * g_.n_embd * 4,
                                cudaMemcpyHostToDevice, st_);
                replicate_streams(c.xr, c.rows, g_.n_embd, c.streams, st_);
            }
            step(c, nullptr, nullptr, first_reads(blocks.front(), c));
        }
        start();
        for (size_t b = 0; b < blocks.size(); ++b) {
            if (b >= ahead && !wait(ran_[b % ahead], b + 1 - ahead)) {
                ahead_ = false;
                stopped = true;
                return true;
            }
            fresh();
            const BlockWeights* next = b + 1 < blocks.size() ? &blocks[b + 1] : nullptr;
            for (int s = 0; s < p.chunks; ++s) block(blocks[b], next, chunks_[s], s + 1 == p.chunks, p.follows);
            cudaEventRecord(ran_[b % ahead], st_);
        }
        fresh();
        for (int s = 0; s < p.chunks; ++s) finish(chunks_[s]);
        if (p.mark) cudaEventRecord(marked_, st_);
        if (st_ != windows_ && !p.follows) {
            cudaEventRecord(ran_[0], st_);
            if (!wait(ran_[0], blocks.size())) return stopped = true;
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace qwada::models::mistral5
