#include "cpu_warm.hpp"
#include "qwada/ggml/ggml.h"
#include "qwada/models/qwen4exp/decode/verify.hpp"
#include "qwada/models/qwen4exp/decode/native_head.hpp"
#include "qwada/models/qwen4exp/decode/gdn_head_split.hpp"
#include "qwada/platform/compiler.hpp"
#include "qwada/kernels/pdl.hpp"
#include "qwada/core/progress.hpp"
#include "qwada/models/qwen4exp/kernels/verify_kernels.hpp"
#include "qwada/models/qwen4exp/kernels/dec_moe.hpp"
#include "qwada/log.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>
#include <immintrin.h>

namespace qwada::core::verify_detail {

// layer `c.layer`'s router rows [e0, e1) on the job's tokens
template <int pt>
QWADA_TARGET_AVX2_FMA_F16C void score_rows(CpuWarm& c, int e0, int e1, const std::atomic<bool>& stop) {
    const int NB = c.n_embd / 32;
    const uint8_t* R = c.rq.data() + (size_t) c.layer * c.n_expert * (c.n_embd / 2);
    const float* S = c.rs.data() + (size_t) c.layer * c.n_expert * NB;
    const __m128i lo4 = _mm_set1_epi8(0x0f), off = _mm_set1_epi8(8);
    // Interleave the two halves in pairs once per worker. Each accumulator lane
    // sums the same four products as the two word dot products it replaces.
    constexpr int max_blocks = qwada::kernels::cpu::MAXC;
    float scales[pt][max_blocks];
    __m256i packed[pt][max_blocks];
    for (int t = 0; t < pt; ++t) {
        if (stop.load(std::memory_order_relaxed)) return;
        for (int b = 0; b < NB; ++b) {
            uint16_t dh;
            std::memcpy(&dh, c.xq + ((size_t) t * NB + b) * 36, 2);
            const uint8_t* in = c.xq + ((size_t) t * NB + b) * 36 + 4;
            const auto lo = _mm_loadu_si128((const __m128i*) in);
            const auto hi = _mm_loadu_si128((const __m128i*) (in + 16));
            packed[t][b] = _mm256_set_m128i(_mm_unpackhi_epi16(lo, hi), _mm_unpacklo_epi16(lo, hi));
            scales[t][b] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(dh)));
        }
    }
    for (int e = e0; e < e1; ++e) {
        if (stop.load(std::memory_order_relaxed)) return;
        __m256 acc[pt];
        for (int t = 0; t < pt; ++t) acc[t] = _mm256_setzero_ps();
        const uint8_t* row = R + (size_t) e * (c.n_embd / 2);
        for (int b = 0; b < NB; ++b) {
            const __m128i q = _mm_loadu_si128((const __m128i*) (row + b * 16));
            const __m128i ql = _mm_sub_epi8(_mm_and_si128(q, lo4), off);
            const __m128i qh = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), lo4), off);
            const __m256i w = _mm256_set_m128i(_mm_unpackhi_epi16(ql, qh), _mm_unpacklo_epi16(ql, qh));
            const float sw = S[(size_t) e * NB + b];
            for (int t = 0; t < pt; ++t) {
                const __m256i x = packed[t][b];
                // Apply the activation sign to the 4-bit weights so even -128
                // has a representable unsigned magnitude. No pair can saturate.
                const auto pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(x), _mm256_sign_epi8(w, x));
                const auto p = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(sw * scales[t][b]), acc[t]);
            }
        }
        for (int t = 0; t < pt; ++t) {
            __m128 v = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
            v = _mm_add_ps(v, _mm_movehl_ps(v, v));
            v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
            c.logits[(size_t) t * c.n_expert + e] = _mm_cvtss_f32(v);
        }
    }
}

void warm_logits(CpuWarm& c, int e0, int e1, const std::atomic<bool>& stop) {
    static_assert(qwada::kernels::kVerifyMaxT == 8);
    switch (c.n_tok) {
        case 1: score_rows<1>(c, e0, e1, stop); break;
        case 2: score_rows<2>(c, e0, e1, stop); break;
        case 3: score_rows<3>(c, e0, e1, stop); break;
        case 4: score_rows<4>(c, e0, e1, stop); break;
        case 5: score_rows<5>(c, e0, e1, stop); break;
        case 6: score_rows<6>(c, e0, e1, stop); break;
        case 7: score_rows<7>(c, e0, e1, stop); break;
        case 8: score_rows<8>(c, e0, e1, stop); break;
    }
}

void warm_window(CpuWarm& c, int64_t pos, int width) {
    // A speculative window advances by the number of retained rows.
    if (pos <= c.last_pos || pos - c.last_pos > c.last_width)
        std::fill(c.bias.begin(), c.bias.end(), 0.0f);
    c.last_pos = pos;
    c.last_width = width;
}

// One useful read suffices even if several tokens route to the same expert.
// Rank by the largest margin over a token's last selected expert.
int warm_rank(CpuWarm& c, int* best) {
    const int NE = c.n_expert, K = std::min(c.k, 16);
    const float* bias = c.bias.data() + (size_t) c.layer * NE;
    float score[512] = {};
    for (int t = 0; t < c.n_tok; ++t) {
        const float* lg = c.logits.data() + (size_t) t * NE;
        int top[16];
        float val[16];
        int m = 0;
        for (int e = 0; e < NE; ++e) {
            const float v = lg[e];
            if (m == K && v <= val[K - 1]) continue;
            int j = m < K ? m++ : K - 1;
            while (j > 0 && val[j - 1] < v) { val[j] = val[j - 1]; top[j] = top[j - 1]; --j; }
            val[j] = v;
            top[j] = e;
        }
        for (int j = 0; j < m; ++j) {
            const int e = top[j];
            if (c.res0[e] >= 0 || (c.res1 != nullptr && c.res1[e] >= 0)) continue;   // a GPU holds it
            // Offset by two so a candidate remains positive even at the minimum bias.
            score[e] = std::max(score[e], (val[j] - val[m - 1]) + 2.0f + bias[e]);
        }
    }
    const int want = std::min(c.max_blobs, (int) CpuWarm::kMaxBlobs);
    int nb = 0;
    for (int e = 0; e < NE; ++e) {
        c.feedback[e] = score[e] > 0.0f ? -0.125f : 0.0f;
        if (score[e] <= 0.0f || (nb == want && score[e] <= score[best[want - 1]])) continue;
        int j = nb < want ? nb++ : want - 1;
        while (j > 0 && score[best[j - 1]] < score[e]) { best[j] = best[j - 1]; --j; }
        best[j] = e;
    }
    c.scored = true;
    return nb;
}

// After idle_stop, reward each distinct CPU expert once. A missed expert gets
// a larger correction than a hit. Age the bias and limit its effect to one logit.
void warm_observe(CpuWarm& c, const int32_t* ids, const int32_t* kind, int count) {
    if (!c.scored) return;
    c.scored = false;
    for (int i = 0; i < count; ++i) {
        const int e = ids[i];
        if (kind[i] < 0 && e >= 0 && e < c.n_expert && c.feedback[e] <= 0.0f)
            c.feedback[e] += 0.25f;
    }
    float* bias = c.bias.data() + (size_t) c.layer * c.n_expert;
    for (int e = 0; e < c.n_expert; ++e)
        bias[e] = std::clamp(bias[e] * 0.9375f + c.feedback[e], -1.0f, 1.0f);
}

// The GPU publishes all IDs but only writes activations for a layer with a miss.
// A PCIe entry is a miss for that copy, but a GPU entry for prediction feedback.
bool warm_host_input(CpuWarm& c, const GpuPlanSink& plan, const int32_t* ids, const float* x, int n, int layer,
                     const int32_t* residency, int layers) {
    const int count = n * c.k;
    if (count > qwada::kernels::kDmCap || plan.counts[1] > count) return false;
    if (c.scored) {
        int32_t kind[qwada::kernels::kDmCap];
        std::fill_n(kind, count, -1);
        for (int i = 0; i < plan.counts[1]; ++i) kind[plan.dst[i]] = 0;
        warm_observe(c, ids, kind, count);
    }
    if (layer + 1 >= layers || (plan.counts[1] == count && plan.counts[2] == 0)) return false;
    const int32_t* here = residency + layer * c.n_expert;
    bool miss = false;
    for (int i = 0; i < count; ++i) {
        if (ids[i] < 0 || ids[i] >= c.n_expert) return false;
        miss |= here[ids[i]] < 0;
    }
    if (!miss) return false;
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_1)->from_float(x, c.host_xq.data(), n * c.n_embd);
    c.layer = layer + 1;
    c.n_tok = n;
    c.res0 = here + c.n_expert;
    c.xq = c.host_xq.data();
    return true;
}

void warm_select(CpuWarm& c) {
    int best[CpuWarm::kMaxBlobs];
    const int nb = warm_rank(c, best);
    c.n_blobs = 0;
    for (int i = 0; i < nb; ++i)
        if (const uint8_t* b = c.src->resident_blob(c.layer, best[i])) c.blobs[c.n_blobs++] = b;
}

namespace {
// one load per 64-byte line of [p, p + n), stopping when `stop` reads true (checked every 4 KB)
uint64_t warm_lines(const uint8_t* p, size_t n, const std::atomic<bool>& stop, bool& halted) {
    uint64_t x = 0;
    for (size_t o = 0; o < n; o += 4096) {
        if (stop.load(std::memory_order_relaxed)) { halted = true; return x; }
        const size_t m = std::min<size_t>(4096, n - o);
        for (size_t q = 0; q + 8 <= m; q += 64) x += *(const volatile uint64_t*) (p + o + q);
    }
    return x;
}
}  // namespace

void warm_job(void* ctx, int w, int W, const std::atomic<bool>& stop) {
    CpuWarm& c = *(CpuWarm*) ctx;
    if (c.delay_ns > 0)   // nothing read until the delay is over
        while (std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() <
               c.t0_ns + c.delay_ns) {
            if (stop.load(std::memory_order_relaxed)) return;
            _mm_pause();
        }
    warm_logits(c, c.n_expert * w / W, c.n_expert * (w + 1) / W, stop);
    if (c.arrive.fetch_add(1, std::memory_order_acq_rel) + 1 == W) {
        if (!stop.load(std::memory_order_relaxed)) warm_select(c);
        c.ready.store(1, std::memory_order_release);
    } else {
        while (c.ready.load(std::memory_order_acquire) == 0) {
            if (stop.load(std::memory_order_relaxed)) return;
            _mm_pause();
        }
    }
    if (c.n_blobs == 0) return;
    const qwada::kernels::cpu::NativeFmt& f = (*c.fmt)[(size_t) c.layer];
    const int D = c.pool != nullptr ? c.pool->domains() : 1, d = qwada::kernels::cpu::ExpertPool::thread_domain();
    uint64_t x = 0;
    bool halted = false;
    if (D > 1 && d >= 0) {
        // Each cache warms its own rows, likeliest expert first. For one
        // token the IQ3_XXS unpack hides more memory latency than Q5_0,
        // so read down first. Wider windows reuse the unpacked weights.
        const size_t g0 = (size_t) c.pool->domain_row(d, (int) f.n_ff), g1 = (size_t) c.pool->domain_row(d + 1, (int) f.n_ff);
        const size_t d0 = (size_t) c.pool->domain_row(d, (int) f.n_embd), d1 = (size_t) c.pool->domain_row(d + 1, (int) f.n_embd);
        size_t off[3] = {g0 * f.gu_row, f.up_off + g0 * f.up_row, f.down_off + d0 * f.d_row};
        size_t len[3] = {(g1 - g0) * f.gu_row, (g1 - g0) * f.up_row, (d1 - d0) * f.d_row};
        if (c.n_tok == 1 && f.gu_type == GGML_TYPE_IQ3_XXS && f.d_type == GGML_TYPE_Q5_0) {
            std::rotate(off, off + 2, off + 3);
            std::rotate(len, len + 2, len + 3);
        }
        const size_t per_blob = len[0] + len[1] + len[2];
        constexpr size_t kChunk = 32 << 10;
        // Start each blob on a new chunk so its first rows survive a short
        // final chunk of the preceding blob.
        const size_t chunks = (per_blob + kChunk - 1) / kChunk;
        for (;;) {
            const size_t at = c.next[d].v.fetch_add(1, std::memory_order_relaxed);
            if (at >= chunks * (size_t) c.n_blobs) break;
            const size_t bi = at / chunks;
            size_t o = (at % chunks) * kChunk, n = std::min(kChunk, per_blob - o);
            for (int s = 0; s < 3 && n > 0; ++s) {   // the chunk may straddle the gate, up and down runs
                if (o >= len[s]) { o -= len[s]; continue; }
                const size_t take = std::min(n, len[s] - o);
                x += warm_lines(c.blobs[bi] + off[s] + o, take, stop, halted);
                n -= take;
                o = 0;
                if (halted) break;
            }
            if (halted) break;
        }
    } else {
        // this worker's part of each expert, likeliest first: the gate and up rows first (computed first), then the
        // down rows, so a read the doorbell cuts short has warmed the start of the computation
        for (int i = 0; i < c.n_blobs && !halted; ++i)
            for (int part = 0; part < 2 && !halted; ++part) {
                const size_t r0 = part == 0 ? 0 : f.down_off, r1 = part == 0 ? f.down_off : f.bytes;
                const size_t per = ((r1 - r0 + (size_t) W - 1) / (size_t) W + 63) & ~(size_t) 63;
                const size_t b0 = std::min(r1, r0 + per * (size_t) w), b1 = std::min(r1, b0 + per);
                x += warm_lines(c.blobs[i] + b0, b1 - b0, stop, halted);
            }
    }
    if (x == 0x9e3779b97f4a7c15ull) c.sink.fetch_add(x, std::memory_order_relaxed);   // keeps the loads
}

// Every layer's BF16 router [n_expert x n_embd] with one scale per 32 values, read once: as int8 codes for the peer's
// warm-up (`q8`, `s8`) and as 4-bit codes in CpuWarm's layout for the CPU pool's (`q4`, `s4`); either may be null.  A
// prediction only.  False when a layer's router is not such a table.
bool router_codes(const WeightTable& wt, const ModelGeometry& g, std::vector<int8_t>* q8, std::vector<float>* s8,
                  std::vector<uint8_t>* q4, std::vector<float>* s4) {
    const int64_t N = g.n_embd, NE = g.n_expert, L = g.n_layers, NB = N / 32;
    if (NE > qwada::kernels::kDmPredExperts || N % 32 != 0) return false;
    std::vector<uint16_t> src((size_t) (NE * N));
    if (q8 != nullptr) {
        q8->assign((size_t) (L * NE * N), 0);
        s8->assign((size_t) (L * NE * NB), 0.0f);
    }
    if (q4 != nullptr) {
        q4->assign((size_t) (L * NE * N / 2), 0);
        s4->assign((size_t) (L * NE * NB), 0.0f);
    }
    for (int64_t l = 0; l < L; ++l) {
        const WeightRef* w = LayerView(wt, l).get("ffn_gate_inp.weight");
        if (w == nullptr || w->bytes != (uint64_t) (NE * N * 2)) return false;
        if (cudaMemcpy(src.data(), w->data, (size_t) w->bytes, cudaMemcpyDefault) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        for (int64_t r = 0; r < NE; ++r)
            for (int64_t b = 0; b < NB; ++b) {
                float v[32], amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const uint32_t u = (uint32_t) src[(size_t) (r * N + b * 32 + i)] << 16;
                    std::memcpy(&v[i], &u, 4);
                    amax = std::max(amax, std::fabs(v[i]));
                }
                const size_t blk = (size_t) ((l * NE + r) * NB + b);
                if (q8 != nullptr) {
                    const float d = amax / 127.0f;
                    (*s8)[blk] = d;
                    for (int i = 0; i < 32; ++i)
                        (*q8)[blk * 32 + (size_t) i] = (int8_t) (d > 0.0f ? std::lrintf(v[i] / d) : 0);
                }
                if (q4 != nullptr) {   // value i in the low nibble of byte i, value i + 16 in its high nibble, code + 8
                    const float d = amax / 7.0f;
                    (*s4)[blk] = d;
                    uint8_t* out = q4->data() + blk * 16;
                    for (int i = 0; i < 16; ++i) {
                        const long c0 = d > 0.0f ? std::lrintf(v[i] / d) : 0, c1 = d > 0.0f ? std::lrintf(v[i + 16] / d) : 0;
                        out[i] = (uint8_t) ((std::clamp<long>(c0, -7, 7) + 8) | ((std::clamp<long>(c1, -7, 7) + 8) << 4));
                    }
                }
            }
    }
    return true;
}

// The peer warm-up's predictor rows (router_codes' int8 ones) on the current device.
bool warm_router(const std::vector<int8_t>& q, const std::vector<float>& sc, int8_t** rq, float** rs) {
    if (cudaMalloc((void**) rq, q.size()) != cudaSuccess || cudaMalloc((void**) rs, sc.size() * 4) != cudaSuccess ||
        cudaMemcpy(*rq, q.data(), q.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(*rs, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        if (*rq) cudaFree(*rq);
        if (*rs) cudaFree(*rs);
        *rq = nullptr;
        *rs = nullptr;
        return false;
    }
    return true;
}

}  // namespace qwada::core::verify_detail
