// src/models/mistral5/session.cpp - the sessions' shared scratch, a session's buffers and the settling of a window's kept rows
// (adapted from Basalt).
#include "models/mistral5/session.hpp"

#include "models/mistral5/bump.hpp"
#include "qwada/kernels/mxfp4_experts.hpp"

#include <algorithm>

namespace qwada::models::mistral5 {
namespace bk = qwada::kernels;

namespace {

uint64_t q8_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (uint64_t) (K / 32) * 36; }

void lay_work(Work& w, const Mistral5Model& m, int R, Bump& b) {
    const Geometry& g = m.geo();
    const int64_t E = g.n_embd, P = (int64_t) R * g.n_used, qd = (int64_t) g.n_head * g.head_dim, context = m.context();
    int64_t wide = std::max<int64_t>({(int64_t) g.n_ff, qd, 2 * E, (int64_t) g.gdp.out_cols()});
    for (const BlockWeights& bw : m.blocks()) wide = std::max(wide, bw.moe.sh_up.rows);
    if (m.mtp()) wide = std::max(wide, m.mtp()->moe.sh_up.rows);
    w.R = R;
    b.take(w.streams, (uint64_t) R * kStreams * E);
    for (float** p : {&w.xa, &w.xr, &w.xf, &w.upd, &w.routed, &w.hn, &w.xln}) b.take(*p, (uint64_t) R * E);
    b.take(w.proj, (uint64_t) R * std::max<int64_t>({(int64_t) g.gdp.conv_cols() + g.gdp.out_cols(), qd + 2 * g.head_dim, 2 * E}));
    b.take(w.go, (uint64_t) R * g.gdp.out_cols());
    b.take(w.gn, (uint64_t) R * g.gdp.out_cols());
    b.take(w.iq, (uint64_t) R * g.idx_heads * g.idx_dim);
    b.take(w.qf, (uint64_t) R * g.idx_heads * g.idx_dim);
    b.take(w.kw, (uint64_t) R * ((g.idx_dim + g.idx_heads + 15) / 16 * 16));
    b.take(w.qw, (uint64_t) R * kIdxMaxHeads);
    b.take(w.ffh, (uint64_t) R * wide);
    b.bytes(w.xq, q8_bytes(R, wide));
    b.take(w.rlog, (uint64_t) R * g.n_expert);
    b.take(w.rw, (uint64_t) P);
    b.take(w.lat, (uint64_t) R * g.n_latent);
    b.take(w.latn, (uint64_t) R * g.n_latent);
    b.take(w.ex_rows, (uint64_t) P * g.n_latent);
    b.take(w.ids, (uint64_t) P);
    b.bytes(w.exq, q8_bytes(R, g.n_latent));
    b.take(w.ex_ptr, (uint64_t) P);
    b.take(w.ex_start, (uint64_t) P + 2);
    b.take(w.ex_ng, 1);
    b.take(w.ex_dst, (uint64_t) P);
    b.take(w.ex_tok, (uint64_t) P);
    b.bytes(w.ex_scr, bk::mxfp4_expert_scratch_bytes(bk::mxfp4_expert_layout(g.n_latent, g.n_ff_exp, g.clamp), P));
    b.take(w.scores, (uint64_t) R * context);
    b.take(w.sel, (uint64_t) R * g.top_k);
    b.bytes(w.attn_scr, attn_scratch_bytes(R, g.n_head, g.top_k, context));
    b.bytes(w.top_scr, idx_topk_scratch_bytes(R, g.top_k, context));
    b.take(w.io, (uint64_t) 2 * R);
}

/// Runs `lay` once to count and once over a device block of that size.
template <class F>
bool device_block(void*& block, F&& lay) {
    Bump count;
    lay(count);
    if (cudaMalloc(&block, count.at) != cudaSuccess || cudaMemset(block, 0, count.at) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    Bump b{static_cast<uint8_t*>(block), 0};
    lay(b);
    return true;
}

}  // namespace

Shared::~Shared() {
    if (stream) cudaStreamSynchronize(stream);
    prompt.reset();
    for (cudaEvent_t e : {fork, join})
        if (e) cudaEventDestroy(e);
    if (side) cudaStreamDestroy(side);
    if (stream) cudaStreamDestroy(stream);
    if (block) cudaFree(block);
}

bool Shared::init(const Mistral5Model& m, std::string& err) {
    int least = 0, greatest = 0;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithPriority(&side, cudaStreamNonBlocking, greatest) != cudaSuccess ||
        cudaEventCreateWithFlags(&fork, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&join, cudaEventDisableTiming) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    const int64_t E = m.geo().n_embd, V = m.geo().n_vocab;
    const bool ok = device_block(block, [&](Bump& b) {
        lay_work(w, m, kRows, b);
        if (!m.mtp()) return;
        lay_work(dw, m, 1, b);
        b.take(hin, (uint64_t) E);
        b.take(cat, (uint64_t) 2 * E);
        b.take(x, (uint64_t) E);
        b.take(res, (uint64_t) E);
        b.take(logits, (uint64_t) V);
        b.bytes(pick_scr, draft_pick_scratch_bytes((int) V));
    });
    if (!ok) {
        err = "out of device memory for the sessions' scratch";
        return false;
    }
    if (m.mtp() && !vocab.init(m.head())) {
        err = "out of device memory for the drafter's tokens";
        return false;
    }
    prompt = std::make_unique<PromptPath>(m);
    return prompt->init(stream, err);
}

Session::~Session() {
    if (stream_) cudaStreamSynchronize(stream_);
    for (cudaEvent_t e : stage_ev_)
        if (e) cudaEventDestroy(e);
    for (void* p : {own_, cells_mem_, (void*) hist_})
        if (p) cudaFree(p);
    if (pinned_) cudaFreeHost(pinned_);
}

bool Session::init(std::string& err) {
    stream_ = cur_ = sh_.stream;
    for (cudaEvent_t& e : stage_ev_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create an event";
            return false;
        }
    const bool mtp = m_.mtp() != nullptr;
    // a position's cells side by side: each sparse attention layer's key/value row and indexer key, then the MTP block's
    std::vector<int64_t> at;
    const auto cell = [&](size_t bytes) {
        at.push_back(cs_);
        cs_ += (int64_t) (bytes + 15) / 16 * 16;
    };
    for (int i = 0; i < g_.sdsa_layers(); ++i) cell(kv_row_bytes(m_.kv_fmt())), cell(kIdxRowBytes);
    if (mtp) cell(kv_row_bytes(KvFmt::Bf16)), cell(kIdxRowBytes);
    if (cudaMalloc(&cells_mem_, (size_t) cs_ * (size_t) m_.context()) != cudaSuccess) {
        cudaGetLastError();
        err = "--max-context " + std::to_string(m_.context()) + " needs " + std::to_string(cs_ * m_.context() >> 20) +
              " MiB of VRAM a slot for its caches";
        return false;
    }
    cells_ = static_cast<uint8_t*>(cells_mem_);
    for (int i = 0; i < g_.sdsa_layers(); ++i)
        caches_.push_back({cells_ + at[(size_t) 2 * i], cells_ + at[(size_t) 2 * i + 1], m_.kv_fmt(), cs_});
    if (mtp) mtp_cache_ = {cells_ + at[at.size() - 2], cells_ + at[at.size() - 1], KvFmt::Bf16, cs_};

    const GdpShape& gs = g_.gdp;
    const uint64_t ng = (uint64_t) g_.gdp_layers(), cc = (uint64_t) gs.conv_cols(), E = (uint64_t) g_.n_embd, V = (uint64_t) g_.n_vocab;
    gs_floats_ = ng * gs.heads * kGdpV * kGdpK;
    gconv_floats_ = ng * (gs.conv - 1) * cc;
    const bool ok = device_block(own_, [&](Bump& b) {
        b.take(gs_, gs_floats_);
        b.take(gs_win_, gs_floats_);
        b.take(gconv_, gconv_floats_);
        b.take(rec_in_, ng * kRows * cc);
        b.take(rec_conv_, ng * kRows * cc);
        b.take(rec_ab_, ng * kRows * gs.heads * (1 + gs.n));
        b.take(logits_, kRows * V);
        b.take(h_last_, (1 + kRows) * E);
        tap_ = h_last_ + E;
        b.take(pick_, kRows);
        b.take(bias_, V);
        b.take(bias_row_, V);
        b.take(dio_, 2 * kMaxDrafts + 1);
        b.take(dprob_, kMaxDrafts);
    });
    if (!ok) {
        err = "out of device memory for a slot's state";
        return false;
    }
    Bump host;
    const auto lay_host = [&](Bump& b) {
        b.take(io_h_, (uint64_t) kStage * 2 * kRows);
        b.take(pick_h_, kRows);
        b.take(dio_h_, 2 * kMaxDrafts + 1);
        b.take(dprob_h_, kMaxDrafts);
    };
    lay_host(host);
    if (cudaHostAlloc(&pinned_, host.at, cudaHostAllocDefault) != cudaSuccess) {
        err = "cannot pin the staging";
        return false;
    }
    Bump b{static_cast<uint8_t*>(pinned_), 0};
    lay_host(b);
    bk::sampler_greedy_reserve(kRows, g_.n_vocab, stream_);
    return check(err);
}

model::Result Session::prepare() {
    std::string err;
    if (!m_.place_experts(err)) return fail(err);
    return {};
}

std::string Session::info_words() const {
    return std::string("kv=") + (m_.kv_fmt() == KvFmt::Fp8 ? "fp8" : "int8") +
           " expert_slots=" + std::to_string(m_.experts().slots());
}

Session::ExpertCounts Session::expert_counts() const {
    ExpertCounts c;
    c.lookups = lookups_;
    c.hits = lookups_ - m_.experts().cpu_pairs();
    return c;
}

bool Session::check(std::string& err) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

int64_t Session::keys_of(int64_t last) const {
    int64_t k = 1024;
    while (k < last + 1) k <<= 1;
    return std::min<int64_t>(k, m_.context());
}

bool Session::run(Graphs& g, uint64_t key, const std::function<void(const std::function<void()>&)>& launches, std::string& err) {
    try {
        if (const auto it = g.parts.find(key); it != g.parts.end()) {
            for (const core::CapturedGraph& p : it->second)
                if (!p.launch(stream_, err)) return false;
        } else if (g.direct.insert(key).second) {
            launches([] {});
        } else {
            std::vector<core::CapturedGraph> parts(1);
            bool ok = parts.back().begin(stream_, err);
            if (!ok) return false;
            launches([&] {
                ok = ok && parts.back().end(stream_, err);
                parts.emplace_back();
                ok = ok && parts.back().begin(stream_, err);
            });
            if (!ok || !parts.back().end(stream_, err)) return false;
            for (const core::CapturedGraph& p : parts)
                if (!p.launch(stream_, err)) return false;
            g.parts.emplace(key, std::move(parts));
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return check(err);
}

bool Session::settle(int64_t pos, std::string& err) {
    if (pos == 0) {   // a new conversation
        win_pos_ = 0;
        win_rows_ = 0;
        mtp_next_ = 0;
        cudaMemsetAsync(gs_, 0, gs_floats_ * 4, stream_);
        cudaMemsetAsync(gconv_, 0, gconv_floats_ * 4, stream_);
        return true;
    }
    const int64_t kept = pos - win_pos_;
    if (win_rows_ == 0 && kept == 0) return true;
    if (kept < 1 || kept > win_rows_) {
        err = "position " + std::to_string(pos) + " does not follow the last window (" + std::to_string(win_pos_) + " + " +
              std::to_string(win_rows_) + " rows)";
        return false;
    }
    const int n = (int) kept;
    // the MTP block's rows whose next token is known: the one before the window (its state in h_last_) and the kept but the last
    const bool before = m_.mtp() && mtp_next_ < win_pos_;
    const int known = m_.mtp() ? n - 1 + before : 0;
    if (known > 0) stage(sh_.w, win_tok_.data() + !before, known, win_pos_ - before);
    const uint64_t key = ((uint64_t) before << 16) | ((uint64_t) win_rows_ << 8) | (uint64_t) n;
    if (!run(settles_, key, [&](const auto&) { settle_rows(n, known, before ? h_last_ : tap_); }, err)) return false;
    if (m_.mtp()) mtp_next_ = win_pos_ + n - 1;
    win_pos_ = pos;
    win_rows_ = 0;
    return true;
}

// The window's first n rows into the kept states; `known` rows of the MTP block, their states at `h`.
void Session::settle_rows(int n, int known, const float* h) {
    const GdpShape& gs = g_.gdp;
    const int64_t cc = gs.conv_cols(), abw = (int64_t) gs.heads * (1 + gs.n), E = g_.n_embd;
    const size_t sf = (size_t) gs.heads * kGdpV * kGdpK;
    if (n == win_rows_) {
        cudaMemcpyAsync(gs_, gs_win_, gs_floats_ * 4, cudaMemcpyDeviceToDevice, stream_);
    } else {
        for (const BlockWeights& b : m_.blocks())
            if (b.b.kind == Kind::Gdp)
                gdp_scan(rec_conv_ + (size_t) b.state * kRows * cc, rec_ab_ + (size_t) b.state * kRows * abw, abw,
                         gs_ + (size_t) b.state * sf, gs_ + (size_t) b.state * sf, n, gs, nullptr, stream_);
    }
    gdp_conv_commit(rec_in_, cc, (int64_t) kRows * cc, gconv_, g_.gdp_layers(), n, gs, stream_);
    if (!m_.mtp()) return;
    if (known > 0) mtp_history(known, h);
    cudaMemcpyAsync(h_last_, tap_ + (size_t) (n - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
}

}  // namespace qwada::models::mistral5
