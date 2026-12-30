// src/models/mistral5/prompt.cpp - see prompt.hpp: the slots borrowed, the buffers, the products and the experts' staging.
#include "models/mistral5/prompt.hpp"
#include "qwada/core/landed_copy.hpp"

#include "models/mistral5/bump.hpp"
#include "qwada/kernels/dequant_bf16.hpp"
#include "qwada/kernels/elementwise.hpp"
#include "qwada/log.hpp"
#include "qwada/prefill/moe_mxfp4.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <stdexcept>

namespace qwada::models::mistral5 {
namespace bk = qwada::kernels;
namespace mx = qwada::prefill::mxfp4;

namespace {
constexpr uint64_t kBlasWorkspace = 32ull << 20;
// n in even parts, each rounded up to whole kMinChunks
int64_t part(int64_t n, int64_t parts) {
    constexpr int64_t step = PromptPath::kMinChunk;
    return (n + parts * step - 1) / (parts * step) * step;
}
int64_t key_bound(int64_t last, int64_t context) {
    constexpr int64_t step = PromptPath::kKeyStep;
    return std::min((last + step - 1) / step * step, context);
}
// the longest of all chunks cost more slots than one pass earns back
int widest(int64_t rows) { return rows > PromptPath::kPassRows ? PromptPath::kMaxChunk : PromptPath::kMaxChosen; }
constexpr int kScoreRows = 32;   // rows a pass of the indexer's scores takes at least
constexpr const char* kArea = "qwada mistral5";
}  // namespace

PromptPath::~PromptPath() {
    for (cudaStream_t s : {own_, copy_})
        if (s) cudaStreamSynchronize(s);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_, ran_[0], ran_[1], ran_[2], before_, chose_, copy_from_, copy_to_, guess_used_[0],
                          guess_used_[1]})
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : guessed_)
        if (e) cudaEventDestroy(e);
    if (pinned_) cudaFreeHost(pinned_);
    for (cudaStream_t s : {own_, copy_})
        if (s) cudaStreamDestroy(s);
}

bool PromptPath::init(cudaStream_t windows, std::string& err) {
    st_ = windows_ = windows;
    bool ok = cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) == cudaSuccess && cudaStreamCreateWithFlags(&own_, cudaStreamNonBlocking) == cudaSuccess;
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_, &ran_[0], &ran_[1], &ran_[2], &before_, &chose_, &guess_used_[0], &guess_used_[1]})
        ok = ok && cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess;
    for (cudaEvent_t& e : guessed_) ok = ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
    for (cudaEvent_t* e : {&copy_from_, &copy_to_}) ok = ok && cudaEventCreate(e) == cudaSuccess;
    const auto lay_host = [&](Bump& b) {
        b.take(io_h_, 2 * (uint64_t) kPassRows + std::max(kMaxPass, kMaxParts));
        b.take(ids_h_, (uint64_t) kMaxChosen * g_.n_used);
        b.take(lat_h_, (uint64_t) kMaxChosen * g_.n_latent);
        b.take(cpu_pair_, kCpuPairs);
        b.take(cpu_rows_, (uint64_t) kCpuPairs * g_.n_latent);
        b.take(blobs_h_, (uint64_t) kRounds * Experts::kParts * g_.n_expert);
        b.take(counts_h_, (uint64_t) g_.n_moe * g_.n_expert);
    };
    Bump host;
    lay_host(host);
    ok = ok && cudaHostAlloc(&pinned_, host.at, cudaHostAllocMapped) == cudaSuccess;
    if (ok) {
        Bump b{static_cast<uint8_t*>(pinned_), 0};
        lay_host(b);
    }
    cublasHandle_t h = nullptr;
    if (!ok || cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        cudaGetLastError();
        err = "cannot open the prompt path";
        return false;
    }
    blas_ = h;
    return cublasSetStream(h, st_) == CUBLAS_STATUS_SUCCESS;
}

void PromptPath::lay(GdpBuf& b, Bump& a, int64_t R) const {
    const GdpShape& s = g_.gdp;
    a.take(b.hi, (uint64_t) R * g_.n_embd);
    a.take(b.lo, (uint64_t) R * g_.n_embd);
    a.take(b.proj, (uint64_t) R * (s.conv_cols() + s.out_cols()));
    a.take(b.ab, (uint64_t) R * gdp_prompt_ab_cols(s));
    a.take(b.conv, (uint64_t) R * s.conv_cols());
    a.take(b.go, (uint64_t) R * s.out_cols());
    a.take(b.gn, (uint64_t) R * s.out_cols());
}

// The scores come last: they take what the range has left.
void PromptPath::lay(SdsaBuf& b, Bump& a, int64_t R) const {
    const uint64_t E = (uint64_t) g_.n_embd, qd = (uint64_t) g_.n_head * g_.head_dim, iq = (uint64_t) g_.idx_heads * g_.idx_dim;
    a.take(b.hi, (uint64_t) R * std::max(2 * E, qd));
    a.take(b.lo, (uint64_t) R * E);
    a.take(b.cat, (uint64_t) R * 2 * E);
    a.take(b.proj, (uint64_t) R * (qd + 2 * g_.head_dim));
    a.take(b.kw, (uint64_t) R * ((g_.idx_dim + g_.idx_heads + 15) / 16 * 16));
    a.take(b.xln, (uint64_t) R * E);
    a.take(b.iq, (uint64_t) R * iq);
    a.take(b.qf, (uint64_t) R * iq);
    a.take(b.qw, (uint64_t) R * kIdxMaxHeads);
    a.take(b.att, (uint64_t) R * qd);
    a.take(b.sel, (uint64_t) R * g_.top_k);
    a.bytes(b.top, idx_topk_scratch_bytes((int) R, g_.top_k, last_));
    a.take(b.scores, (uint64_t) kScoreRows * last_);
}

void PromptPath::lay(MoeBuf& b, Bump& a, int64_t R) const {
    const uint64_t P = (uint64_t) R * g_.n_used, L = (uint64_t) g_.n_latent;
    a.take(b.hi, (uint64_t) R * g_.n_embd);
    a.take(b.lo, (uint64_t) R * g_.n_embd);
    a.take(b.rlog, (uint64_t) R * g_.n_expert);
    a.take(b.lat, R * L);
    a.take(b.rw, P);
    a.take(b.ids, P);
    a.take(b.pair, P);
    a.take(b.tok, P);
    a.bytes(b.act, mx::act_bytes(R, g_.n_latent));
    a.bytes(b.group, mx::group_bytes((int64_t) P, g_.n_expert));
    a.bytes(b.hidden, mx::act_bytes((int64_t) P, g_.n_ff_exp));
    a.take(b.rows, P * L);
    a.take(b.latn, R * L);
}

void PromptPath::lay(MlpBuf& b, Bump& a, int64_t R) const {
    int64_t wide = g_.n_ff;
    for (const BlockWeights& w : m_.blocks()) wide = std::max(wide, w.moe.sh_up.rows);
    a.take(b.x, (uint64_t) R * g_.n_embd);
    a.take(b.v, (uint64_t) (R * wide));
    a.take(b.h, (uint64_t) (R * wide));
}

// `off`: the halves a layer lacks on the card at most.
void PromptPath::lay_all(Bump& a, int R, int S, int off) {
    // the halves a layer's staging holds: every one off the card, or about what a read of one chunk copies in at once
    stage_n_ = chosen_ ? std::min(off, std::clamp(32 + R / 12, 64, 384)) : off;
    guess_n_ = chosen_ ? std::min(off, kGuesses) : 0;
    const uint64_t E = (uint64_t) g_.n_embd;
    for (int s = 0; s < S; ++s) {
        a.take(chunks_[s].streams, (uint64_t) R * kStreams * E);
        a.take(chunks_[s].tokens, (uint64_t) R);
        a.take(chunks_[s].pos, (uint64_t) R + kMaxParts);
    }
    a.take(xa_, R * E);
    a.take(xr_, R * E);
    a.take(routed_, R * E);
    a.take(upd_, (R + 1) * E);
    if (upd_) upd_ += E;
    const auto values = [](const Mx8& m) { return (uint64_t) m.rows * (uint64_t) m.K; };
    wide_values_ = 0;
    for (const BlockWeights& b : m_.blocks()) {
        uint64_t n = 0;
        for (const Mx8* m : {&b.gdp.in, &b.gdp.out, &b.sdsa.qkv, &b.sdsa.out, &b.sdsa.idx_q, &b.up, &b.down, &b.moe.sh_up, &b.moe.sh_down})
            n += values(*m);
        wide_values_ = std::max(wide_values_, n);
    }
    if (const MtpWeights* mt = m_.mtp()) wide_values_ = std::max(wide_values_, values(mt->eh) + values(mt->sdsa.qkv));
    a.take(wide_, wide_values_);
    a.bytes(blas_ws_, kBlasWorkspace);
    a.take(blobs_, (uint64_t) g_.n_moe * Experts::kParts * g_.n_expert);
    a.take(round_blobs_, (uint64_t) Experts::kParts * g_.n_expert);
    scratch_bytes_ = 0;
    const auto size = [&](auto buf) {
        Bump n;
        lay(buf, n, R);
        scratch_bytes_ = std::max(scratch_bytes_, n.at);
    };
    size(GdpBuf{}), size(SdsaBuf{}), size(MoeBuf{}), size(MlpBuf{});
    a.take(scratch_, scratch_bytes_);
    moe_scratch_ = scratch_;
    if (chosen_) {
        Bump n;
        MoeBuf b;
        lay(b, n, R);
        a.take(moe_scratch_, n.at);
    }
    a.take(staging_, (uint64_t) stage_n_ * (uint64_t) m_.experts().slot_bytes() * (chosen_ ? 1 : 2));
    a.take(guess_, (uint64_t) guess_n_ * 2 * (uint64_t) m_.experts().slot_bytes());
}

// What the buffers of S chunks of R rows take when a layer has at most `off` halves off the card.
int64_t PromptPath::bytes(int R, int S, int off) {
    chosen_ = S == 1 && R <= kMaxChosen;
    Bump n;
    lay_all(n, R, S, off);
    return (int64_t) n.at;
}

int64_t PromptPath::least_slots() {
    if (least_ > 0) return least_;
    last_ = m_.context();
    const int64_t slot = m_.experts().slot_bytes();
    return least_ = m_.experts().slots() - m_.experts().lendable() + (bytes(kLeastChunk, 1, g_.n_expert * Experts::kParts) + slot - 1) / slot;
}

void PromptPath::longest(int64_t rows, int& R, int& S) {
    const int64_t pass = part(rows, (rows + kPassRows - 1) / kPassRows);
    S = (int) ((pass + widest(rows) - 1) / widest(rows)), R = (int) part(pass, S);
}

int64_t PromptPath::most_slots(int64_t rows, int64_t last) {
    int R = 0, S = 0;
    longest(rows, R, S);
    last_ = key_bound(last, m_.context());
    const int64_t slot = m_.experts().slot_bytes();
    return m_.experts().slots() - m_.experts().lendable() + (bytes(R, S, g_.n_expert * Experts::kParts) + slot - 1) / slot;
}

bool PromptPath::serves(int64_t rows, int64_t last) const {
    const bool chosen = rows <= kMaxChosen;
    return open_ && last <= last_ && chosen == chosen_ && (chosen ? rows <= R_ : std::min<int64_t>(rows, kPassRows) <= (int64_t) R_ * S_);
}

bool PromptPath::begin(int64_t rows, int64_t last, bool& room, std::string& err) {
    room = true;
    if (serves(rows, last)) return true;
    if (!end(err)) return false;
    last_ = key_bound(last, m_.context());
    Experts& ex = m_.experts();
    if (cudaStreamSynchronize(windows_) != cudaSuccess || !wait()) {
        err = "the stream failed";
        return false;
    }
    ex.turn();
    if (!ex.settle(err)) return false;
    const int64_t slot = ex.slot_bytes(), most = ex.lendable();
    int R = 0, S = 0;
    int64_t lent = 0;
    const auto fits = [&] {
        // lending slots leaves more experts to stage
        const auto need = [&](int64_t l) { return bytes(R, S, ex.most_off(l)); };
        for (lent = 0; lent <= most && lent * slot < need(lent);) lent = (need(lent) + slot - 1) / slot;
        return lent <= most;
    };
    // the longest passes there is room for, of the longest chunks
    bool found = false;
    for (int64_t pass = part(rows, (rows + kPassRows - 1) / kPassRows); !found; pass = part(pass, 2)) {
        for (int chunk = widest(rows); !found && chunk >= kLeastChunk; chunk /= 2) {
            S = (int) ((pass + chunk - 1) / chunk), R = (int) part(pass, S);
            found = fits();
        }
        if (!found && pass == kMinChunk) return room = false, true;
    }
    Bump a{ex.lend(lent), 0};
    R_ = R, S_ = S;
    lay_all(a, R, S, ex.most_off(lent));
    const int E = g_.n_expert;
    std::vector<unsigned long long> at((size_t) g_.n_moe * Experts::kParts * E);
    copies_.assign((size_t) g_.n_moe, {});
    for (int l = 0; l < g_.n_moe; ++l) {
        int k = 0, prev = -2;
        for (int i = 0; i < E * Experts::kParts; ++i) {
            const int e = i / Experts::kParts, part = i % Experts::kParts;
            const uint8_t* dev = ex.copy(l, e, part);
            if (!dev && !chosen_) {
                std::vector<Copy>& c = copies_[(size_t) l];
                if (prev == i - 1) ++c.back().n;   // neighbours in RAM and in the staging
                else c.push_back({ex.host(l, e) + part * slot, k, 1});
                prev = i;
                dev = staging_ + ((size_t) (l & 1) * stage_n_ + k++) * slot;
            }
            at[((size_t) l * Experts::kParts + part) * E + e] = (unsigned long long) dev;
        }
    }
    open_ = true;
    ahead_ = false;
    st_ = chosen_ ? windows_ : own_;
    counted_.assign((size_t) g_.n_moe, 0);
    wide_at_.clear();
    wide_used_ = 0;
    if (core::landed_copy(blobs_, at.data(), at.size() * 8) != cudaSuccess ||
        cublasSetStream((cublasHandle_t) blas_, st_) != CUBLAS_STATUS_SUCCESS ||
        cublasSetWorkspace((cublasHandle_t) blas_, blas_ws_, kBlasWorkspace) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot write the prompt path's tables";
        return false;
    }
    log::info(kArea, "prompt path: chunks of %d rows, %d a pass, %.2f GiB lent by %lld experts, %s", R, S,
              (double) (lent * slot) / 1073741824.0, (long long) (lent + 1) / Experts::kParts, chosen_ ? "copying the chosen ones in" : "copying every one in");
    return true;
}

bool PromptPath::follow() {
    return st_ == windows_ || (cudaEventRecord(before_, windows_) == cudaSuccess && cudaStreamWaitEvent(st_, before_, 0) == cudaSuccess);
}

bool PromptPath::end(std::string& err) {
    if (!open_ || passing_) return true;
    open_ = false;
    if (cudaStreamSynchronize(windows_) != cudaSuccess || !wait() || cudaStreamSynchronize(copy_) != cudaSuccess) {
        err = "the prompt path's streams failed";
        return false;
    }
    for (int l = 0; l < g_.n_moe; ++l) m_.experts().saw(l, counts_h_ + (size_t) l * g_.n_expert, counted_[(size_t) l]);
    return m_.experts().restore(err);
}

const uint16_t* PromptPath::widened(const Mx8& m) {
    for (const auto& [from, to] : wide_at_)
        if (from == m.w) return to;
    const uint64_t n = (uint64_t) m.rows * (uint64_t) m.K;
    if (wide_used_ + n > wide_values_) throw std::runtime_error("the prompt path's widened weights are full");
    uint16_t* to = wide_ + wide_used_;
    bk::mxfp8_bf16(m.w, m.rows, m.K, to, st_);
    wide_used_ += n;
    wide_at_.emplace_back(m.w, to);
    return to;
}

// y [rows][ld_y] = (add: +=) x [rows][K] . w^T (w [n_out][K]).
void PromptPath::gemm(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y, bool add) {
    const float one = 1.0f, beta = add ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx((cublasHandle_t) blas_, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w,
                                          CUDA_R_16BF, (int) K, x, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("the prompt path's product: cuBLAS status " + std::to_string((int) e));
}

// x = hi + lo in BF16 halves.
void PromptPath::split(const float* x, int64_t n, uint16_t* hi, uint16_t* lo) {
    bk::f32_to_bf16_bulk(x, hi, n, st_);
    cudaMemcpyAsync(lo, hi, (size_t) n * 2, cudaMemcpyDeviceToDevice, st_);
    bf16_rest(x, lo, n, st_);
}

void PromptPath::product(const Bf16& m, const uint16_t* hi, const uint16_t* lo, int rows, float* y, int64_t ld_y) {
    gemm(m.w, m.rows, m.K, hi, rows, y, ld_y, false);
    gemm(m.w, m.rows, m.K, lo, rows, y, ld_y, true);
}

void PromptPath::product(const Mx8& m, const uint16_t* x, int rows, float* y) {
    gemm(widened(m), m.rows, m.K, x, rows, y, m.rows, false);
}

// The layer's halves without a copy into its part of the staging, once the layer two before it is done with that part.
void PromptPath::issue(int layer) {
    const int b = layer & 1;
    const size_t slot = (size_t) m_.experts().slot_bytes();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    for (const Copy& c : copies_[(size_t) layer])
        cudaMemcpyAsync(staging_ + ((size_t) b * stage_n_ + c.at) * slot, c.from, (size_t) c.n * slot, cudaMemcpyHostToDevice, copy_);
    cudaEventRecord(copied_[b], copy_);
}

void PromptPath::start() {
    if (stage_n_ == 0 || chosen_ || std::exchange(ahead_, false)) return;
    for (cudaEvent_t e : done_) cudaEventRecord(e, st_);
    for (int l = 0; l < std::min(2, g_.n_moe); ++l) issue(l);
}

}  // namespace qwada::models::mistral5
