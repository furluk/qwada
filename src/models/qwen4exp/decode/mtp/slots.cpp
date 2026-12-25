#include "common.hpp"
#include "qwada/core/spin_wait.hpp"
#include "qwada/models/qwen4exp/kernels/qsa_seg.hpp"

// One draft round for the sequences of a batch window. A first graph appends the K/V of every row the window kept, each
// to its own sequence's store. A second one drafts: row s is sequence s, and a later step runs while some sequence wants
// one. The rows the drafts continue from come first in the first graph, so the second finds them in its rows.

namespace qwada::core {

using namespace mtp_detail;
using qwada::kernels::kChainRows;
using qwada::kernels::QsaSeg;

namespace {
constexpr int kStep = 4;       // ints of a step record
constexpr int kRowStep = 4;    // the first graph exists for multiples of this many rows
constexpr uint64_t kEmpty = 0xffffffffull;   // token -1
int32_t token_of(uint64_t v) { return (int32_t) (uint32_t) v; }
float prob_of(uint64_t v) {
    const uint32_t b = (uint32_t) (v >> 32);
    float p;
    std::memcpy(&p, &b, sizeof p);
    return p;
}
}  // namespace

// The device mirror of the host inputs of a round: records of the window's rows, then of kChainRows rows a step.
struct MtpDrafter::SlotInputs {
    static constexpr int rows = kSlotRows + kMtpChainMax * kChainRows;
    static int at(int j) { return kSlotRows + j * kChainRows; }   // step j's first record
    int32_t tok[kSlotRows];
    int32_t step[rows][kStep];
    QsaSeg kv[rows];           // where a row's K/V goes; slot -1: nowhere
    QsaSeg read[kChainRows];   // the K/V a draft row attends to
    int32_t limit[kChainRows];
    float th[kChainRows];
    int32_t pos[1];            // [rows][n_head]
    static size_t bytes(int64_t heads) { return offsetof(SlotInputs, pos) + rows * (size_t) heads * sizeof(int32_t); }
};

bool MtpDrafter::init_slots(std::string& err) {
    const OnDevice on_device(device_);
    const size_t bytes = SlotInputs::bytes(g_->n_head), out = (size_t) kMtpChainMax * kChainRows * sizeof(uint64_t);
    auto mapped = [](size_t n, auto*& h, auto*& d) {
        if (cudaHostAlloc((void**) &h, n, cudaHostAllocMapped) != cudaSuccess) return false;
        std::memset((void*) h, 0, n);
        return cudaHostGetDevicePointer((void**) &d, (void*) h, 0) == cudaSuccess;
    };
    const int64_t pages = st_.n_pages;
    std::vector<int32_t> table((size_t) (n_stores_ * pages));
    if (!mapped(bytes, slot_host_, slot_mapped_) || !mapped(out, slot_out_, slot_out_dev_) ||
        cudaMalloc((void**) &slot_in_, bytes) != cudaSuccess ||
        cudaMalloc((void**) &slot_hist_, (size_t) kChainRows * kMtpChainMax * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &slot_pages_, table.size() * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc((void**) &slot_kv_, (size_t) n_stores_ * sizeof(qwada::kernels::QsaSegSlot)) != cudaSuccess) {
        err = "mtp: the batch rounds' inputs do not fit";
        return false;
    }
    vram_ += bytes + table.size() * sizeof(int32_t);
    std::vector<qwada::kernels::QsaSegSlot> kv((size_t) n_stores_);
    for (int id = 0; id < n_stores_; ++id) {
        for (int64_t p = 0; p < pages; ++p) table[(size_t) (id * pages + p)] = (int32_t) (p % store_ring_[(size_t) id]);
        const auto& a = stores_[(size_t) id];
        auto& k = kv[(size_t) id];
        k.k_q = (int8_t*) a[0]; k.v_q = (int8_t*) a[1];
        k.k_scale = (uint16_t*) a[2]; k.v_scale = (uint16_t*) a[3];
        k.page_table = slot_pages_ + id * pages;
        k.max_cells = (int32_t) st_.max_cells;
    }
    if (cudaMemcpy(slot_pages_, table.data(), table.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(slot_kv_, kv.data(), kv.size() * sizeof kv[0], cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "mtp: the batch rounds' tables could not be uploaded";
        return false;
    }
    return true;
}

// The hyper-connection read `name` of rows [first, first + T), up to eight. With `apply` it first writes bo_ through inj_.
// Its q8_1 rows go to `xq`, and with `route` the router's picks to ids_ and w_.
void MtpDrafter::slot_read(const char* name, int first, int T, bool apply, const float* write, const float* write_inj,
                           float* inject, float* out, uint8_t* xq, bool route, cudaStream_t cs) {
    using namespace qwada::kernels;
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss_->k;
    const std::string p(name);
    float* const R = R_ + first * HC * N;
    const float* w_norm = f32((p + "hc_norm.weight").c_str());
    const uint16_t* down = bf16((p + "input_mix_weight_down.weight").c_str());
    const uint16_t* up = bf16((p + "input_mix_weight_up.weight").c_str());
    const uint16_t* w_inject = inject ? bf16((p + "block_inject_weight.weight").c_str()) : nullptr;
    bool quantized = false, routed = false;
    if (hc_fused_supported()) {
        HcFusedArgs h;
        h.T = T; h.R = R; h.R_out = R; h.apply = apply; h.bo_prev = write; h.inj_prev = write_inj;
        h.w_norm = w_norm; h.w_down = down; h.w_up = up; h.w_inject = w_inject; h.eps = EPS;
        h.lo = lo_ + first * g.hc_lr; h.rs = rs_ + first * HC; h.inject_out = inject; h.mixed = out;
        h.xn = xn_ + first * HC * N;
        const auto& shape = qwada::models::qwen4exp::active_shape();
        if (route && g.n_expert == shape.n_expert && K == shape.top_k) {
            h.w_router = bf16("mlp.gate.weight"); h.logits = logits_; h.ids = ids_; h.weights = w_;
            routed = true;
        } else if (hc_fused_q8_rows_ok()) {
            h.xq = xq;
            quantized = true;
        }
        hc_fused_read(h, cs);
    } else {
        FusedGrArgs a[kFusedGrMaxT];
        for (int t = 0; t < T; ++t) {
            a[t].R = R + t * HC * N; a[t].R_out = R + t * HC * N; a[t].apply = apply;
            if (apply) { a[t].bo_prev = write + t * N; a[t].inj_prev = write_inj + t * HC; }
            a[t].w_norm = w_norm; a[t].w_down = down; a[t].w_up = up; a[t].w_inject = w_inject; a[t].eps = EPS;
            a[t].lo = lo_ + (first + t) * g.hc_lr; a[t].rs = rs_ + (first + t) * HC;
            a[t].inject_out = inject ? inject + t * HC : nullptr; a[t].mixed = out + t * N;
        }
        fused_gr_read_multi(a, T, xn_ + first * HC * N, cs);
    }
    if (!quantized && xq != nullptr) native_quantize_q8_1(out, xq, (int) N, T, cs);
    if (!route || routed) return;
    for (int t = 0; t < T; ++t) {
        float* const l = logits_ + t * g.n_expert;
        bf16_gemv_fp32_mmvf(out + t * N, bf16("mlp.gate.weight"), l, (int) N, (int) g.n_expert, cs);
        if (native_router_supported(g.n_expert, K))
            native_router(l, ids_ + t * K, w_ + t * K, (int) g.n_expert, (int) K, cs);
        else router_top10(l, 1, (int) g.n_expert, (int) K, ids_ + t * K, w_ + t * K, cs);
    }
}

// Rows [0, T) from their tokens and hidden inputs up to the attention's q8_1 rows, and their K/V into the stores on cs2_
// (joined by the caller). `rec` is their first record.
bool MtpDrafter::record_slot_front(int T, int rec, std::string& err) {
    using namespace qwada::kernels;
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, HC = g.hc, HD = g.head_dim, NKV = g.n_head_kv;
    const size_t q8_row = native_q8_1_bytes((int) N, 1);
    add_streams_broadcast(h2_, e2_, R_, N, (int) HC, T, cs_);
    for (int t = 0; t < T; t += 8)
        slot_read("attn_hyper_connection.", t, std::min(8, T - t), false, nullptr, nullptr, inj_ + t * HC, mixed_ + t * N,
                  xq_ + t * q8_row, false, cs_);
    fork(cs_);
    for (int t = 0; t < T; t += 8) {
        const int n = std::min(8, T - t);
        native_mmvq(GGML_Q8_0, q8("self_attn.k_proj.weight"), xq_ + t * q8_row, kcur_ + t * NKV * HD, (int) N,
                    (int) (NKV * HD), n, cs2_);
        native_mmvq(GGML_Q8_0, q8("self_attn.v_proj.weight"), xq_ + t * q8_row, vcur_ + t * NKV * HD, (int) N,
                    (int) (NKV * HD), n, cs2_);
    }
    QsaDecKvPost kp;
    kp.kcur = kcur_; kp.vcur = vcur_; kp.pos_k = slot_in_->pos + rec * g.n_head; kp.pos_stride = (int) g.n_head;
    kp.k_norm = f32("self_attn.k_norm.weight"); kp.steps = slot_in_->step[rec]; kp.eps = EPS; kp.part = 1;
    qsa_dec_kv_post_seg(kp, {slot_kv_, slot_in_->kv + rec, nullptr, T, 1}, T, shapes_of(g), rope_scaling(), cs2_);
    return true;
}

// The first graph: the round's inputs and the K/V of T rows.
bool MtpDrafter::capture_slot_rows(int T, std::string& err) {
    cudaGraphExec_t& exec = slot_rows_exec_[T / kRowStep];
    if (exec) return true;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    bool ok = true;
    try {
        qwada::kernels::copy_i32_from_mapped((int32_t*) slot_in_, (const int32_t*) slot_mapped_,
                                              (int64_t) (SlotInputs::bytes(g_->n_head) / sizeof(int32_t)), cs_);
        qwada::kernels::copy_i32_from_mapped(tok_, slot_mapped_->tok, T, cs_);
        fork(cs_);
        ok = record_embed(T, xq2_, cs2_, err);
        record_hidden(Rin_, T, xq_, cs_);
        join(cs_);
        ok = ok && record_slot_front(T, 0, err);
        join(cs_);
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        ok = false;
    }
    return finish_capture(cs_, ok, exec, "batch rows", err);
}

// Draft j of S sequences. Step 0 continues the first graph's rows, a later one the draft before it.
bool MtpDrafter::record_slot_step(int S, int j, int steps, std::string& err) {
    using namespace qwada::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t N = g.n_embd, HC = g.hc, K = ss_->k, NH = g.n_head, HD = g.head_dim;
    const int rec = SlotInputs::at(j);
    const cudaStream_t cs = cs_;
    int32_t* const step = slot_in_->step[rec];
    try {
        if (j > 0) {   // the step before left the hidden inputs in h2_
            if (!record_embed(S, xq2_, cs, err) || !record_slot_front(S, rec, err)) return false;
        }
        native_mmvq(GGML_Q8_0, q8("self_attn.q_proj.weight"), xq_, qfull_, (int) N, (int) (NH * 2 * HD), S, cs);
        QsaDecQPost qp;
        qp.q_full = qfull_; qp.qcur = qcur_; qp.pos_q = slot_in_->pos + rec * NH;
        qp.q_norm = f32("self_attn.q_norm.weight"); qp.eps = EPS;
        qsa_dec_q_post(qp, S, s, rope_scaling(), cs);
        if (window_ > 0) window_ids(step, S, (int) window_, ident_, cap_, cs);
        if (j > 0) join(cs);
        qsa_dec_attn_seg(qcur_, {slot_kv_, slot_in_->read, nullptr, S, S}, true, ident_, step, cap_, s, attn_scratch_, attn_,
                         S, cs, qfull_, attn32_, xq_);
        native_mmvq(GGML_Q8_0, q8("self_attn.o_proj.weight"), xq_, bo_, (int) (NH * HD), (int) N, S, cs);
        slot_read("mlp_hyper_connection.", 0, S, true, bo_, inj_, inj2_, mixed_, nullptr, true, cs);

        fork(cs);
        NativeSharedWeights nsw;
        nsw.gate_type = nsw.up_type = nsw.down_type = GGML_Q8_0;
        nsw.gate_data = q8("mlp.shared_expert.gate_proj.weight");
        nsw.up_data = q8("mlp.shared_expert.up_proj.weight");
        nsw.down_data = q8("mlp.shared_expert.down_proj.weight");
        nsw.q8_1 = xq_;
        float* const up = slot_shared_ + kChainRows * g.n_ff;
        shared_expert_multi(S, mixed_, nsw, bf16("mlp.shared_expert_gate.weight"), slot_shared_, up, up + kChainRows * g.n_ff,
                            shared_, N, g.n_ff, cs2_);
        moe_group_resident(ids_, (int) (S * K), (int) K, experts_, (int64_t) cpu::q2_blob_bytes(g.n_embd, g.n_ff), grp_ptr_,
                           grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
        quantize_q8_0_scaled(mixed_, hit_xq_, hit_xs_, (int64_t) S * N, cs);
        moe_grouped_s2(grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, S * K, S * K, hit_xq_, hit_xs_, hit_scratch_,
                       parts_, cs);
        join(cs);
        native_moe_combine_multi(parts_, w_, shared_, y_, N, K, S, cs);

        slot_read("hyper_connection_mixer.", 0, S, true, y_, inj2_, nullptr, sample_, xq_, false, cs);
        const bool next = j + 1 < steps;
        if (next) {   // the next draft's hidden inputs beside the head
            fork(cs);
            record_hidden(R_, S, xq2_, cs2_);
        }
        record_pick(0, xq_, nullptr, cs, S);
        if (next) join(cs);
        ChainRowsEnd e;
        e.ids = out_ids_; e.probs = probs_; e.tok = tok_; e.out = slot_out_dev_; e.hist = slot_hist_;
        e.th = slot_in_->th; e.limit = slot_in_->limit; e.j = j; e.rows = S;
        e.cond = ctail_ != nullptr;
        e.cond_h = ctail_ ? *ctail_ : 0;
        mtp_rows_end(e, cs);
        return true;
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
}

bool MtpDrafter::capture_slot_chain(int S, std::string& err) {
    cudaGraphExec_t& exec = slot_chain_exec_[tier_][S];
    if (exec) return true;
    const int steps = slot_steps();
    if (capture_chain(exec, steps, [&](int j, std::string& e) { return record_slot_step(S, j, steps, e); })) return true;
    err = "mtp: capturing the batch drafts failed";
    return false;
}

bool MtpDrafter::prewarm_slots(std::string& err) {
    if (n_stores_ == 0) return true;
    const OnDevice on_device(device_);
    const int saved = tier_;
    bool ok = true;
    for (int T = kRowStep; ok && T <= kSlotRows; T += kRowStep) ok = capture_slot_rows(T, err);
    for (int tier = 0; ok && tier < (tier2_.empty() ? 1 : 2); ++tier) {
        if (!tier2_.empty()) tier_ = tier;
        for (int S = 1; ok && S <= std::min(n_stores_, kChainRows); ++S) ok = capture_slot_chain(S, err);
    }
    tier_ = saved;
    return ok;
}

bool MtpDrafter::launch_slots(SlotRound* seqs, int n, const float* window_rows, std::string& err) {
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    const int64_t NH = g_->n_head, HCN = g_->hc * g_->n_embd, ps = shapes_of(*g_).page_size;
    int total = 0, S = 0;
    bool working = false;
    slot_steps_ = 0;
    for (int i = 0; i < n; ++i) {
        SlotRound& r = seqs[i];
        r.n = 0;
        total += r.rows;
        if (r.id < 0 || r.id >= n_stores_ || r.rows < 1 || r.limit < 0) { err = "mtp: batch round out of range"; return false; }
        working |= r.id == cur_;
        const int64_t backed = store_pages_[(size_t) r.id] * ps, last = r.pos + r.rows - 1;
        if (last >= backed) { err = "mtp: a batch row lies past its K/V"; return false; }
        r.limit = (int) std::min<int64_t>({r.limit, slot_steps(), backed - last});
        r.row = r.limit > 0 ? S++ : -1;
        slot_steps_ = std::max(slot_steps_, r.limit);
    }
    if (n < 1 || total > kSlotRows || S > kChainRows) { err = "mtp: too many batch rows"; return false; }
    if (working && !use_main(err)) return false;   // the stores hold every sequence of the round
    for (int i = 0; i < n; ++i) {
        const SlotRound& r = seqs[i];
        note_store(r.id, r.pos, r.pos + r.rows + std::max(0, r.limit - 1));
        if (n_xcap_ > 0) for (int t = 0; t < r.rows; ++t) ctx_note(r.tokens[t]);
    }
    if (n_xcap_ > 0) ctx_flush(cs_);
    if (S > 0 && !tier2_.empty()) {
        for (int i = 0; i < n; ++i)
            for (int t = 0; t < seqs[i].rows; ++t) {
                const int32_t v = seqs[i].tokens[t];
                if (v >= 0 && v < (int32_t) tier2_.size() && tier2_[(size_t) v]) tier2_recent_ = 32;
            }
        tier_ = tier2_recent_ > 0 ? 1 : 0;
        if (tier2_recent_ > 0) --tier2_recent_;
    }
    const int T = (total + kRowStep - 1) / kRowStep * kRowStep;
    if (!capture_slot_rows(T, err) || (S > 0 && !capture_slot_chain(S, err))) return false;
    if (cs_busy_) {
        if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = "mtp: its stream failed"; return false; }
        cs_busy_ = false;
    }

    SlotInputs& in = *slot_host_;
    int from[kSlotRows];
    auto put = [&](int at, int slot, int64_t cell) {
        const int32_t c = (int32_t) cell;
        const int32_t record[kStep] = {c, c + 1, (c + 1) / 4, c + 1};
        std::copy_n(record, kStep, in.step[at]);
        std::fill_n(in.pos + at * NH, NH, c);
        in.kv[at] = {slot, at, 1, 0};
    };
    int next = S;
    for (int i = 0; i < n; ++i) {
        const SlotRound& r = seqs[i];
        for (int t = 0; t < r.rows; ++t) {
            const int at = r.row >= 0 && t == r.rows - 1 ? r.row : next++;
            in.tok[at] = r.tokens[t];
            from[at] = r.row0 + t;
            put(at, r.id, r.pos + t);
        }
        if (r.row < 0) continue;
        const int64_t last = r.pos + r.rows - 1;
        // a sequence that wants no draft j still has a row in it: the row reads a cell it has, and writes none
        for (int j = 0; j < slot_steps_; ++j)
            put(SlotInputs::at(j) + r.row, j > 0 && j < r.limit ? r.id : -1, last + std::min(j, r.limit - 1));
        in.read[r.row] = {r.id, r.row, 1, 0};
        in.limit[r.row] = r.limit;
        in.th[r.row] = r.th;
    }
    for (int at = total; at < T; ++at) {
        in.tok[at] = 0;
        put(at, -1, 0);
    }
    for (int j = 0; j < slot_steps_; ++j)
        for (int r = 0; r < S; ++r) ((volatile uint64_t*) slot_out_)[j * kChainRows + r] = kEmpty;
    std::atomic_thread_fence(std::memory_order_seq_cst);

    qwada::kernels::CopyRange copies[kSlotRows];
    int nc = 0;
    for (int at = 0; at < total;) {   // runs of rows that follow each other in the window
        int m = 1;
        while (at + m < total && from[at + m] == from[at] + m) ++m;
        copies[nc++] = {Rin_ + at * HCN, window_rows + from[at] * HCN, (int64_t) (m * HCN * sizeof(float))};
        at += m;
    }
    if (relay_src_ == nullptr) {
        qwada::kernels::copy_ranges(copies, nc, cs_);
    } else {   // the window ran on another GPU
        for (int i = 0; i < nc; ++i)
            if (cudaMemcpyAsync(copies[i].dst, copies[i].src, (size_t) copies[i].bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                err = "mtp: relaying the window rows failed";
                return false;
            }
    }
    cs_busy_ = true;
    if (cudaGraphLaunch(slot_rows_exec_[T / kRowStep], cs_) != cudaSuccess ||
        (S > 0 && cudaGraphLaunch(slot_chain_exec_[tier_][S], cs_) != cudaSuccess)) {
        err = std::string("mtp batch draft: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    (void) cudaStreamQuery(cs_);
    for (int i = 0; i < n; ++i) {
        SlotRound& r = seqs[i];
        if (r.ple != nullptr && !(r.ple->ple.ready() && r.ple->ple.table != nullptr)) r.ple = nullptr;
        if (r.row < 0 || r.ple == nullptr) continue;
        std::copy_n(r.ple->ple_prev, 2, r.ple_prev);
        prefetch_ple_rows(*r.ple, r.ple_prev, r.tokens[r.rows - 1]);
    }
    ++rounds;
    ms_draft += ms_since(t0);
    return true;
}

bool MtpDrafter::collect_slots(SlotRound* seqs, int n, std::string& err) {
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    bool more = slot_steps_ > 0;
    for (int j = 0; more && j < slot_steps_; ++j) {
        more = false;
        for (int i = 0; i < n; ++i) {
            SlotRound& r = seqs[i];
            if (r.row < 0 || r.n != j || j >= r.limit || (j > 0 && !draft_keep(r.probs, j - 1, r.th))) continue;
            const volatile uint64_t* slot = (const volatile uint64_t*) slot_out_ + j * kChainRows + r.row;
            uint32_t spins = 0;
            SpinWait spin;
            while (token_of(*slot) < 0) {
                spin();
                if ((++spins & (spin.yielding() ? 63u : 1023u)) == 0 && cudaStreamQuery(cs_) != cudaErrorNotReady) break;
            }
            const uint64_t v = *slot;
            if (token_of(v) < 0) {
                err = std::string("mtp batch draft: ") + cudaGetErrorString(cudaStreamSynchronize(cs_));
                return false;
            }
            r.drafts[j] = token_of(v);
            r.probs[j] = prob_of(v);
            r.n = j + 1;
            more = true;
            if (r.ple != nullptr && draft_keep(r.probs, j, r.th)) prefetch_ple_rows(*r.ple, r.ple_prev, r.drafts[j]);
        }
    }
    ms_draft += ms_since(t0);
    return true;
}

}  // namespace qwada::core
