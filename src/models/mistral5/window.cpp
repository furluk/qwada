// src/models/mistral5/window.cpp - the slots' memory, the graphs, the staging of a call's rows and the settling of the windows'
// kept rows (adapted from Basalt).
#include "models/mistral5/window.hpp"

#include "models/mistral5/bump.hpp"
#include "qwada/kernels/mxfp4_experts.hpp"
#include "qwada/kernels/sampler.hpp"
#include "qwada/log.hpp"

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
    b.take(w.ab, (uint64_t) R * g.gdp.heads * (1 + g.gdp.n));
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
    b.take(w.ex_ptr, (uint64_t) P * Experts::kParts);
    b.take(w.ex_start, (uint64_t) P + 2);
    b.take(w.ex_ng, 1);
    b.take(w.ex_dst, (uint64_t) P);
    b.take(w.ex_tok, (uint64_t) P);
    b.bytes(w.ex_scr, bk::mxfp4_expert_scratch_bytes(bk::mxfp4_expert_layout(g.n_latent, g.n_ff_exp, g.clamp), P));
    b.take(w.scores, (uint64_t) R * context);
    b.take(w.sel, (uint64_t) R * g.top_k);
    b.bytes(w.attn_scr, attn_scratch_bytes(R, g.n_head, g.top_k, context));
    b.bytes(w.top_scr, idx_topk_scratch_bytes(R, g.top_k, context));
}

/// The least power of two from n on, at most `most`: the count a graph launches, the entries past n empty.
int padded(int n, int most) {
    int k = 1;
    while (k < n) k <<= 1;
    return std::min(k, most);
}

}  // namespace

Windows::~Windows() {
    if (stream_) cudaStreamSynchronize(stream_);
    prompt_.reset();
    for (cudaEvent_t e : {fork_, join_})
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : stage_ev_)
        if (e) cudaEventDestroy(e);
    if (side_) cudaStreamDestroy(side_);
    if (stream_) cudaStreamDestroy(stream_);
    if (block_) cudaFree(block_);
    if (pinned_) cudaFreeHost(pinned_);
}

bool Windows::init(int slots, std::string& err) {
    slots_ = std::max(slots, 1);
    taken_.assign((size_t) slots_, false);
    int least = 0, greatest = 0;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    bool ok = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) == cudaSuccess &&
              cudaStreamCreateWithPriority(&side_, cudaStreamNonBlocking, greatest) == cudaSuccess &&
              cudaEventCreateWithFlags(&fork_, cudaEventDisableTiming) == cudaSuccess &&
              cudaEventCreateWithFlags(&join_, cudaEventDisableTiming) == cudaSuccess;
    for (cudaEvent_t& e : stage_ev_) ok = ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
    if (!ok) {
        err = "cannot create a stream";
        return false;
    }
    cur_ = stream_;
    // a position's rows side by side, and its indexer keys: each sparse attention layer's, then the MTP block's
    const bool mtp = m_.mtp() != nullptr;
    const int layers = g_.sdsa_layers();
    const auto cell = [](size_t bytes) { return (int64_t) (bytes + 15) / 16 * 16; };
    const auto fmt = [&](int i) { return i < layers ? m_.kv_fmt() : KvFmt::Bf16; };
    std::vector<int64_t> at{0};
    for (int i = 0; i < layers + mtp; ++i) at.push_back(at.back() + cell(kv_row_bytes(fmt(i))));
    const int64_t key = cell(kIdxRowBytes);
    if (!cells_.open(slots_, m_.context(), at.back(), key * (layers + mtp), err)) return false;
    for (int i = 0; i < layers + mtp; ++i)
        caches_.push_back({cells_.values() + at[(size_t) i], cells_.keys() + i * key, fmt(i), cells_.value_bytes(), cells_.key_bytes()});
    want_.assign((size_t) slots_, 0), end_ = want_;
    seen_.assign((size_t) slots_, 0), used_ = seen_;
    if (const uint64_t ram = m_.kv_ram(cells_.stride() * cells_.value_bytes() * slots_); ram > 0 && cells_.elastic()) {
        if (!cells_.open_ram(ram + kSwap * cells_.granule(), err)) return false;
        resident_ = m_.kv_resident();
        log::info("qwada mistral5", "K/V: the newest %lld positions in VRAM, older and idle ones in %llu MiB of pinned RAM",
                  (long long) resident_, (unsigned long long) (ram >> 20));
    }
    for (int s = 0; s < slots_; ++s)
        if (!hold(s, 0, err)) return false;

    const GdpShape& gs = g_.gdp;
    const uint64_t S = (uint64_t) slots_, D = std::min<uint64_t>(S, kRuns), ng = (uint64_t) g_.gdp_layers(), cc = (uint64_t) gs.conv_cols(),
                   E = (uint64_t) g_.n_embd, V = (uint64_t) g_.n_vocab;
    gs_floats_ = ng * gs.heads * kGdpV * kGdpK;
    gconv_floats_ = ng * (gs.conv - 1) * cc;
    const auto lay = [&](Bump& b) {
        b.take(rt_, 1);
        b.take(gs_, S * gs_floats_);
        b.take(gs_win_, S * gs_floats_);
        b.take(gconv_, S * gconv_floats_);
        b.take(rec_in_, ng * S * kRows * cc);
        b.take(rec_conv_, ng * S * kRows * cc);
        b.take(rec_ab_, ng * S * kRows * gs.heads * (1 + gs.n));
        b.take(tap_, S * (1 + kRows) * E);
        b.take(logits_, kRows * V);
        b.take(bias_row_, V);
        b.take(pick_, kRows);
        lay_work(w_, m_, kRows, b);
        if (!mtp) return;
        lay_work(dw_, m_, (int) D, b);
        b.take(dt_, 1);
        b.take(cat_, D * 2 * E);
        b.take(x_, D * E);
        b.take(res_, D * E);
        b.take(lo_, D * DraftVocab::kBase);
        b.take(hi_, D * DraftVocab::kMore);
        b.bytes(pick_scr_, draft_pick_scratch_bytes(DraftVocab::kBase + DraftVocab::kMore, (int) D));
    };
    const auto lay_host = [&](Bump& b) {
        b.take(rt_h_, kStage);
        b.take(pick_h_, kRows);
        b.take(dt_h_, 1);
    };
    Bump device, host;
    lay(device), lay_host(host);
    if (cudaMalloc(&block_, device.at) != cudaSuccess || cudaMemset(block_, 0, device.at) != cudaSuccess ||
        cudaHostAlloc(&pinned_, host.at, cudaHostAllocMapped) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the slots' states";
        return false;
    }
    device = {static_cast<uint8_t*>(block_), 0}, host = {static_cast<uint8_t*>(pinned_), 0};
    lay(device), lay_host(host);
    if (mtp && !vocab_.init(m_.head())) {
        err = "out of device memory for the drafter's tokens";
        return false;
    }
    bk::sampler_greedy_reserve(kRows, g_.n_vocab, stream_);
    prompt_ = std::make_unique<PromptPath>(m_);
    return prompt_->init(stream_, err) && check(err);
}

int Windows::take_slot() {
    const auto it = std::find(taken_.begin(), taken_.end(), false);
    if (it == taken_.end()) return -1;
    *it = true;
    return (int) (it - taken_.begin());
}

void Windows::free_slot(int slot) {
    cudaStreamSynchronize(stream_);
    taken_[(size_t) slot] = false;
    want_[(size_t) slot] = 0;
}

std::vector<SdsaCache> Windows::caches(int slot) const {
    std::vector<SdsaCache> out = caches_;
    for (SdsaCache& c : out) c.kv += first_cell(slot) * c.kv_cs, c.idx += first_cell(slot) * c.idx_cs;
    return out;
}

bool Windows::check(std::string& err) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

int64_t Windows::keys_of(int64_t last) const {
    int64_t k = 1024;
    while (k < last + 1) k <<= 1;
    return std::min<int64_t>(k, m_.context());
}

bool Windows::run(Graphs& g, uint64_t key, const std::function<void(const std::function<void()>&)>& launches, std::string& err) {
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

RowTable& Windows::table() {
    const size_t i = (size_t) (stage_n_ % kStage);
    cudaEventSynchronize(stage_ev_[i]);
    return rt_h_[i] = RowTable{};
}

// By a kernel: a copy would queue behind the experts a read beside the window copies in.
void Windows::stage() {
    const size_t i = (size_t) (stage_n_++ % kStage);
    mapped_copy(rt_h_ + i, rt_, sizeof(RowTable), stream_);
    cudaEventRecord(stage_ev_[i], stream_);
}

bool Windows::settle(const Lane* lanes, int n, std::string& err) {
    std::vector<const Lane*> some;
    int rows = 0;
    for (int i = 0; i < n; ++i) {
        SlotState& s = *lanes[i].s;
        const int64_t pos = lanes[i].pos, kept = pos - s.win_pos;
        if (pos == 0) {   // a new conversation
            s.win_pos = s.mtp_next = 0;
            s.win_rows = 0;
            cudaMemsetAsync(gs(s.id), 0, gs_floats_ * 4, stream_);
            cudaMemsetAsync(gconv(s.id), 0, gconv_floats_ * 4, stream_);
            continue;
        }
        if (s.win_rows == 0 && kept == 0) continue;
        if (kept < 1 || kept > s.win_rows) {
            err = "position " + std::to_string(pos) + " does not follow the last window (" + std::to_string(s.win_pos) + " + " +
                  std::to_string(s.win_rows) + " rows)";
            return false;
        }
        if (!some.empty() && (rows + (int) kept > kRows || (int) some.size() == kRuns)) {
            if (!settle_some(some.data(), (int) some.size(), err)) return false;
            some.clear();
            rows = 0;
        }
        some.push_back(&lanes[i]);
        rows += (int) kept;
    }
    return some.empty() || settle_some(some.data(), (int) some.size(), err);
}

// Lanes with kept rows, at most kRows of them.
bool Windows::settle_some(const Lane* const* lanes, int n, std::string& err) {
    RowTable& t = table();
    std::fill(std::begin(t.to), std::end(t.to), -1);
    int known = 0;
    for (int i = 0; i < n; ++i) {
        SlotState& s = *lanes[i]->s;
        const int keep = (int) (lanes[i]->pos - s.win_pos), tap = s.id * (1 + kRows);
        t.runs[i] = {0, s.win_rows, s.id, keep};
        t.from[i] = tap + keep, t.to[i] = tap;
        s.win_pos += keep;
        s.win_rows = 0;
        if (!m_.mtp()) continue;
        // the MTP block's rows whose next token is known: the one before the window and the kept but the last
        for (int64_t p = std::max(s.mtp_next, s.win_pos - keep - 1); p < s.win_pos - 1; ++p, ++known) {
            const int at = (int) (p - (s.win_pos - keep));   // -1: the row before the window
            t.tok[known] = s.win_tok[(size_t) at + 1];
            t.pos[known] = (int32_t) p;
            t.first[known] = (int32_t) first_cell(s.id);
            t.tap[known] = tap + 1 + at;
        }
        s.mtp_next = s.win_pos - 1;
    }
    stage();
    const int runs = padded(n, std::min(kRuns, slots_));
    const uint64_t key = ((uint64_t) runs << 8) | (uint64_t) known;
    return run(settles_, key, [&](const auto&) {
        const GdpKept k{gs_, gconv_, gs_win_, rec_in_, rec_conv_, rec_ab_, slots_, g_.gdp_layers()};
        gdp_settle(k, rt_->runs, runs, g_.gdp, cur_);
        if (!m_.mtp()) return;
        if (known > 0) mtp_history(known);
        copy_rows(tap_, rt_->from, tap_, rt_->to, runs, g_.n_embd, cur_);
    }, err);
}

bool Windows::forward(const Lane* lanes, int n, int head, std::string& err) {
    if (!prompt_->end(err)) return false;
    for (int i = 0; i < n; ++i) {
        const int id = lanes[i].s->id;
        if (!reach(id, lanes[i].pos + lanes[i].rows, err) || !keys_in(id, err)) return false;
        end_[(size_t) id] = lanes[i].pos + lanes[i].rows;
        seen_[(size_t) id] = used_[(size_t) id] = serial_ + 1;
    }
    if (!tidy(err)) return false;
    m_.experts().ready(stream_);
    RowTable& t = table();
    Shape sh;
    int tiles = 0;
    int64_t last = 0;
    for (int i = 0; i < n; ++i) {
        const Lane& l = lanes[i];
        SlotState& s = *l.s;
        t.runs[i] = {sh.rows, l.rows, s.id, 0};
        for (int j = 0; j < l.rows; j += kTileRows) t.tiles[tiles++] = {sh.rows + j, std::min(kTileRows, l.rows - j)};
        for (int j = 0; j < l.rows; ++j) {
            const int r = sh.rows + j;
            t.tok[r] = l.tokens[j];
            t.pos[r] = (int32_t) (l.pos + j);
            t.first[r] = (int32_t) first_cell(s.id);
            t.at[r] = s.id * kRows + j;
            t.tap[r] = s.id * (1 + kRows) + 1 + j;
        }
        sh.rows += l.rows;
        last = std::max(last, l.pos + l.rows - 1);
        s.win_pos = l.pos;
        s.win_rows = l.rows;
        s.win_tok.assign(l.tokens, l.tokens + l.rows);
    }
    sh.runs = padded(n, std::min(kRuns, slots_));
    sh.tiles = padded(tiles, kRows);
    sh.keys = keys_of(last);
    if ((sh.embedded = lanes[0].embeddings != nullptr))
        cudaMemcpyAsync(w_.hn, lanes[0].embeddings, (size_t) sh.rows * g_.n_embd * 4, cudaMemcpyHostToDevice, stream_);
    stage();
    ++serial_;
    lookups_ += (int64_t) sh.rows * g_.n_used * g_.n_moe;
    uint64_t key = (uint64_t) sh.keys;
    for (const int part : {sh.tiles, sh.runs, head, sh.rows, (int) sh.embedded}) key = key << 6 | (uint64_t) part;
    return run(windows_, key, [&](const auto& cut) { window(sh, head, cut); }, err) && !m_.experts().failed(err);
}

}  // namespace qwada::models::mistral5
