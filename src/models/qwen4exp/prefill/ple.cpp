#include "run.hpp"
#include "qwada/models/qwen4exp/prefill/prefill.hpp"
#include "qwada/models/qwen4exp/decode/mtp.hpp"
#include "qwada/models/qwen4exp/kernels/ngram.hpp"
#include "qwada/models/qwen4exp/kernels/ple.hpp"
#include "qwada/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "qwada/models/qwen4exp/kernels/verify_kernels.hpp"
#include "qwada/models/qwen4exp/prefill/gemm.hpp"
#include "qwada/core/peer_experts.hpp"
#include "qwada/models/qwen4exp/prefill/kernels.hpp"
#include "qwada/kernels/dequant_bf16.hpp"
#include "qwada/log.hpp"
#include <algorithm>
#include <exception>
#include <string>
#include <vector>
#include <future>

namespace qwada::prefill {
using namespace detail;

bool Prefill::Run::ple_gather(int64_t c0, int buf, std::string& e) {
    const int64_t T = chunk_len(c0);
    const size_t bytes = ple_batch ? ss.ple.table->packed_bytes((size_t) T) : (size_t) T * N * sizeof(float);
    if (bytes > m.ple_host_bytes || bytes > m.ple_device_bytes) {
        e = "prefill: PLE rows exceed the staging buffers";
        return false;
    }
    auto at = [&](int64_t i) { return i < 2 ? prev0[i] : (int32_t) tokens[i - 2]; };   // prev0, then the tokens
    auto* row = m.ple_rows[buf].data();
    auto name_rows = [&](const int64_t* toks, int64_t count, int32_t before, int32_t last) {
        int32_t pv[2] = {before, last};
        for (int64_t t = 0; t < count; ++t, row += qwada::kernels::PLE_N_HEADS) {
            const int32_t tok = (int32_t) toks[t];
            qwada::kernels::ngram_rows(&tok, pv, 1, ss.ple.consts, row);
            pv[0] = pv[1];
            pv[1] = tok;
        }
    };
    if (joint)
        for (const Part& p : *joint) name_rows(p.tokens, p.n, p.ss->ple_prev[0], p.ss->ple_prev[1]);
    else
        name_rows(tokens + c0, T, at(c0), at(c0 + 1));
    const auto* rows = m.ple_rows[buf].data();
    // the windows run between the layers read rows of the same table: they get in between two slices
    const int64_t slice = owner.between_layers ? 128 : T;
    for (int64_t t = 0; t < T; t += slice) {
        const auto count = (size_t) std::min(slice, T - t);
        const auto* from = rows + t * qwada::kernels::PLE_N_HEADS;
        if (!(ple_batch ? ss.ple.table->gather_packed_rows(from, count, reinterpret_cast<uint8_t*>(m.ple_emb_host[buf]) + ss.ple.table->packed_bytes((size_t) t), e)
                        : ss.ple.table->gather_rows(from, count, m.ple_emb_host[buf] + t * N, e)))
            return false;
    }
    return true;
}

// the chunk's rows onto the device on their own stream once the previous chunk's layer 1 has read the buffer (the
// compute stream waits for them in ple_layer), and the next chunk's gather started
bool Prefill::Run::Chunk::ple_land() {
    if (!ple_pending) return true;
    ple_pending = false;
    const auto tp = Clock::now();
    while (owner.between_layers && ple_next.wait_for(std::chrono::microseconds(200)) != std::future_status::ready)
        if (!owner.between_layers(0, true, err)) return false;
    if (!ple_next.get()) {
        err = ple_next_err;
        return false;
    }
    const size_t bytes = ple_batch ? ss.ple.table->packed_bytes((size_t) T) : (size_t) T * N * sizeof(float);
    cudaError_t status = cudaStreamWaitEvent(m.ple_s, m.ple_free, 0);
    if (status == cudaSuccess)
        status = cudaMemcpyAsync(m.ple_emb, m.ple_emb_host[ple_buf], bytes, cudaMemcpyHostToDevice, m.ple_s);
    if (status == cudaSuccess) status = cudaEventRecord(m.ple_copied[ple_buf], m.ple_s);
    if (status != cudaSuccess) {
        err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(status);
        return false;
    }
    ple_up = ple_buf;
    if (c0 + T < n) {
        // the other buffer's upload (a chunk ago) is done before the SSD thread refills it
        if (cudaEventSynchronize(m.ple_copied[ple_buf ^ 1]) != cudaSuccess) {
            err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        ple_next = std::async(std::launch::async, [&run = run, c1 = c0 + T, b = ple_buf ^ 1] {
            return run.ple_gather(c1, b, run.ple_next_err);
        });
    }
    ple_buf ^= 1;
    if (m.warm.pending && m.warm.run_pos0 == pos0) {
        m.warm.pending = false;
        m.warm.fut = std::async(std::launch::async, [&m = m, sess = m.ss] {
            try {
                constexpr size_t kSlice = 2048;   // tokens per request, so the reader is shared with the chunk reads
                const std::vector<int64_t>& w = m.warm.tok;
                std::vector<uint32_t> rows;
                std::string e;
                for (size_t a = 2; a < w.size(); a += kSlice) {
                    const size_t b = std::min(a + kSlice, w.size());
                    rows.resize((b - a) * qwada::kernels::PLE_N_HEADS);
                    for (size_t i = a; i < b; ++i) {
                        const int32_t tok = (int32_t) w[i];
                        const int32_t pv[2] = {(int32_t) w[i - 2], (int32_t) w[i - 1]};
                        qwada::kernels::ngram_rows(&tok, pv, 1, sess->ple.consts,
                                                    rows.data() + (i - a) * qwada::kernels::PLE_N_HEADS);
                    }
                    if (!sess->ple.table->warm_rows(rows.data(), b - a, e)) return;
                }
            } catch (const std::exception&) {}   // only a warm-up: the later read fetches what is missing
        });
    }
    owner.stats_.ms_ple += ms_since(tp);
    return true;
}

bool Prefill::Run::Chunk::ple_layer(int64_t l) {
    if (l != 1 || !ple_on) return true;
    if (ple_up < 0 || cudaStreamWaitEvent(m.cs, m.ple_copied[ple_up], 0) != cudaSuccess) {
        err = "prefill: the PLE rows were not uploaded";
        return false;
    }
    if (!ple_read(l)) return false;
    if (cudaEventRecord(m.ple_free, m.cs) != cudaSuccess) {   // the next chunk's upload may overwrite ple_emb after this
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool Prefill::Run::Chunk::ple_read(int64_t l) {
    if (l == 1 && ple_on && ple_batch) {
        // the whole chunk at once, in sub-batches carved from the idle scratch region: the key and value
        // projections as GEMMs (a token at a time they re-read the whole BF16 key per token), the rest with the per-token kernels' arithmetic (native_ple_postops_batch)
        const auto tp = Clock::now();
        const qwada::kernels::PleWeights& pw = ss.ple.w;
        const auto& table = *ss.ple.table;
        const int64_t HD = qwada::kernels::ple_hc_dim();
        const auto ple_hist_bytes = [&] { return (size_t) qwada::kernels::NG_HIST * (size_t) HD * sizeof(float); };
        const uint64_t per_token = ple_row_bytes();
        const int64_t SB = std::min<int64_t>(T, (int64_t) (m.batch_bytes / per_token));
        for (const Segment& r : segments) for (int64_t s0 = r.at; s0 < r.at + r.n; s0 += SB) {
            const int64_t nb = std::min(SB, r.at + r.n - s0);
            uint8_t* q = m.region;
            auto carve_f = [&](size_t n) { float* p = (float*) q; q += (n * 4 + 255) & ~(size_t) 255; return p; };
            float* key = carve_f((size_t) nb * HD);
            float* qn = carve_f((size_t) nb * HD);
            float* gated = carve_f((size_t) nb * HD);
            float* val = carve_f((size_t) nb * N);
            float* gate = carve_f((size_t) nb * 4);
            if ((uint64_t) (q - m.region) > m.region_bytes) {
                err = "prefill: PLE projections exceed scratch";
                return false;
            }
            const auto* packed = reinterpret_cast<const uint8_t*>(m.ple_emb) + table.packed_bytes((size_t) s0);
            const uint16_t* bf16 = reinterpret_cast<const uint16_t*>(packed);
            // Both mix buffers are idle until the attention half begins.
            if (!pw.key_bf16 || table.ggml_type() != 30) {
                qwada::kernels::unpack_ple_inputs(table.ggml_type(), packed, nb * N, m.mixed_bf,
                                                  pw.key_bf16 ? nullptr : m.mixed_h, m.cs);
                bf16 = m.mixed_bf;
            }
            if (pw.key_bf16)
                m.gemm.bf16(bf16, pw.key_bf16, key, nb, HD, N);
            else
                m.gemm.native(m.mixed_h, pw.key_native_type, pw.key_native_data, key, nb, HD, N);
            m.gemm.bf16(bf16, pw.value_bf16, val, nb, N, N);
            try {
                const int64_t cut = mark > s0 && mark < s0 + nb ? mark - s0 : 0;
                const auto postops = [&](int64_t at, int64_t rows) {
                    qwada::kernels::native_ple_postops_batch(key + at * HD, m.R + (s0 + at) * D, val + at * N, r.ss->ple.hist, pw, qn,
                                                              gated, gate, (int) rows, m.cs);
                };
                if (mark > 0 && mark == s0) keep(owner.mark_.to->ple_hist, r.ss->ple.hist, ple_hist_bytes());
                if (cut > 0) {
                    postops(0, cut);
                    keep(owner.mark_.to->ple_hist, r.ss->ple.hist, ple_hist_bytes());
                }
                postops(cut, nb - cut);
            } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
        }
        owner.stats_.ms_ple += ms_since(tp);
    } else if (l == 1 && ple_on) {
        const auto tp = Clock::now();
        for (const Segment& r : segments) for (int64_t t = r.at; t < r.at + r.n; ++t) {
            qwada::kernels::PleOut po;
            po.normalized = m.ple_norm;
            po.result = m.R + t * D;
            try {
                qwada::kernels::ple_block(m.ple_emb + t * N, m.R + t * D, r.ss->ple.hist, ss.ple.w, po,
                                           ss.ple.scratch, m.cs);
            } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
            qwada::kernels::ple_history_advance(r.ss->ple.hist, m.ple_norm, m.cs);
        }
        owner.stats_.ms_ple += ms_since(tp);
    }
    return true;
}

}  // namespace qwada::prefill
