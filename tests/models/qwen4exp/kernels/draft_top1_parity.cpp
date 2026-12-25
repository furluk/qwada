// tests/models/qwen4exp/kernels/draft_top1_parity.cpp - draft_top1, the draft head's one-row pick in one launch, against
// the three kernels it replaces (sample_tokens greedy, row_top_prob, map_ids) and a CPU reference.
//   1. Random rows at the draft head's widths (base rows, base + added rows, the whole vocabulary), with masked (-inf)
//      entries, planted ties at the maximum and an all-masked row: the pick and its probability bitwise against the
//      three kernels, the pick against the CPU argmax (lowest index of the largest value), the probability against the
//      CPU softmax (double).  With a step end, its token, slot word and hist[j] are the pick's.
//   2. Warm microbench per width: draft_top1 against the three kernels.
//   3. mtp_rows_end, the chain step's end of several sequences: tokens, slot words and probabilities as given, and the
//      conditional against the host's rule and limits, in a graph as the draft chain runs it.  Warm time per row count.
//   draft_top1_parity [trials]
#include "qwada/core/draft_cum.hpp"
#include "qwada/kernels/sampler.hpp"
#include "qwada/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = qwada::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}

int rows_end(int trials, cudaStream_t s) {
    constexpr int C = k::kChainRows, H = 16;
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    int32_t *ids = nullptr, *tok = nullptr, *limit = nullptr, *ran = nullptr;
    float *probs = nullptr, *hist = nullptr, *th = nullptr;
    uint64_t* out = nullptr;
    ck(cudaMalloc(&ids, C * 4), "ids"); ck(cudaMalloc(&tok, C * 4), "tok"); ck(cudaMalloc(&limit, C * 4), "limit");
    ck(cudaMalloc(&ran, 4), "ran"); ck(cudaMalloc(&probs, C * 4), "probs"); ck(cudaMalloc(&hist, C * H * 4), "hist");
    ck(cudaMalloc(&th, C * 4), "th"); ck(cudaMalloc(&out, H * C * 8), "out");
    int bad = 0, cond_bad = 0, went_on = 0;
    for (int tr = 0; tr < trials; ++tr) {
        const int R = 1 + (int) (rng() % C), j = (int) (rng() % 7);
        int32_t hi[C], hl[C];
        float hp[C], ht[C], hh[C * H];
        for (int r = 0; r < C; ++r) {
            hi[r] = (int32_t) (rng() % 248320);
            hp[r] = u(rng);
            hl[r] = (int) (rng() % 8);
            ht[r] = 0.8f * u(rng);
        }
        for (float& v : hh) v = 0.6f + 0.4f * u(rng);
        // on s, which does not wait for work outside it
        ck(cudaMemcpyAsync(ids, hi, sizeof hi, cudaMemcpyHostToDevice, s), "up");
        ck(cudaMemcpyAsync(probs, hp, sizeof hp, cudaMemcpyHostToDevice, s), "up");
        ck(cudaMemcpyAsync(limit, hl, sizeof hl, cudaMemcpyHostToDevice, s), "up");
        ck(cudaMemcpyAsync(th, ht, sizeof ht, cudaMemcpyHostToDevice, s), "up");
        ck(cudaMemcpyAsync(hist, hh, sizeof hh, cudaMemcpyHostToDevice, s), "up");
        ck(cudaMemsetAsync(ran, 0, 4, s), "ran");
        ck(cudaMemsetAsync(tok, 0xff, C * 4, s), "tok");
        ck(cudaMemsetAsync(out, 0xff, H * C * 8, s), "out");
        cudaGraph_t top = nullptr, first = nullptr;
        cudaGraphConditionalHandle h;
        cudaGraphNode_t end = nullptr, branch = nullptr, body = nullptr;
        ck(cudaGraphCreate(&top, 0), "graph");
        ck(cudaGraphConditionalHandleCreate(&h, top, 0, cudaGraphCondAssignDefault), "handle");
        k::ChainRowsEnd e;
        e.ids = ids; e.probs = probs; e.tok = tok; e.out = out; e.hist = hist; e.th = th; e.limit = limit;
        e.cond_h = (unsigned long long) h; e.j = j; e.rows = R; e.cond = 1;
        ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture");
        k::mtp_rows_end(e, s);
        ck(cudaStreamEndCapture(s, &first), "capture end");
        ck(cudaGraphAddChildGraphNode(&end, top, nullptr, 0, first), "child");
        cudaGraphNodeParams np{};
        np.type = cudaGraphNodeTypeConditional;
        np.conditional.handle = h;
        np.conditional.type = cudaGraphCondTypeIf;
        np.conditional.size = 1;
        ck(cudaGraphAddNode(&branch, top, &end, nullptr, 1, &np), "if");
        cudaMemsetParams mp{};
        mp.dst = ran; mp.elementSize = 4; mp.width = 1; mp.height = 1; mp.value = 1;
        ck(cudaGraphAddMemsetNode(&body, np.conditional.phGraph_out[0], nullptr, 0, &mp), "body");
        cudaGraphExec_t exec = nullptr;
        ck(cudaGraphInstantiate(&exec, top, 0), "instantiate");
        ck(cudaGraphLaunch(exec, s), "launch");
        ck(cudaStreamSynchronize(s), "sync");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(first);
        cudaGraphDestroy(top);
        bool more = false;
        for (int r = 0; r < R; ++r) {
            float c = 1.0f;
            for (int i = 0; i < j; ++i) c *= qwada::core::draft_cum_acc(hh[r * H + i]);
            more |= j + 1 < hl[r] && c * qwada::core::draft_cum_acc(hp[r]) >= ht[r];
        }
        int32_t gt[C], gr = 0;
        uint64_t go[H * C];
        float gh[C * H];
        ck(cudaMemcpy(gt, tok, sizeof gt, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(&gr, ran, 4, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(go, out, sizeof go, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(gh, hist, sizeof gh, cudaMemcpyDeviceToHost), "down");
        for (int r = 0; r < R; ++r) hh[r * H + j] = hp[r];
        bad += std::memcmp(gh, hh, sizeof gh) != 0;
        for (int i = 0; i < H * C; ++i) {
            const int r = i - j * C;
            uint32_t pb = 0;
            if (r >= 0 && r < R) std::memcpy(&pb, &hp[r], 4);
            bad += go[i] != (r >= 0 && r < R ? (uint64_t) (uint32_t) hi[r] | ((uint64_t) pb << 32) : ~0ull);
        }
        for (int r = 0; r < C; ++r) bad += gt[r] != (r < R ? hi[r] : -1);
        cond_bad += (gr != 0) != more;
        went_on += more;
    }
    std::printf("mtp_rows_end, %d trials: tokens, words and probabilities %s (%d); conditional %s (%d; the chain goes on in %d)"
                " | warm", trials, bad ? "FAIL" : "exact", bad, cond_bad ? "FAIL" : "the host's rule", cond_bad, went_on);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int R : {1, 4, 8}) {
        k::ChainRowsEnd e;
        e.ids = ids; e.probs = probs; e.tok = tok; e.out = out; e.hist = hist; e.j = 3; e.rows = R;
        for (int i = 0; i < 210; ++i) {
            if (i == 10) cudaEventRecord(e0, s);
            k::mtp_rows_end(e, s);
        }
        cudaEventRecord(e1, s);
        ck(cudaEventSynchronize(e1), "bench");
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        std::printf(" %d rows %.1f us%s", R, ms * 1e3f / 200.0f, R == 8 ? "\n" : ",");
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    for (void* p : {(void*) ids, (void*) tok, (void*) limit, (void*) ran, (void*) probs, (void*) hist, (void*) th, (void*) out})
        cudaFree(p);
    return bad || cond_bad;
}
}  // namespace

int main(int argc, char** argv) {
    const int trials = argc > 1 ? std::atoi(argv[1]) : 200;
    const int widths[] = {40282, 106056, 248320};
    const int max_n = 248320;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    cudaStream_t s;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    float *d_l = nullptr, *d_p = nullptr, *d_hist = nullptr;
    int32_t *d_map = nullptr, *d_id = nullptr, *d_tok = nullptr;
    uint64_t* d_slot = nullptr;
    ck(cudaMalloc(&d_l, (size_t) max_n * 4), "l");
    ck(cudaMalloc(&d_map, (size_t) max_n * 4), "map");
    ck(cudaMalloc(&d_id, 64), "id");
    ck(cudaMalloc(&d_p, 64), "p");
    ck(cudaMalloc(&d_tok, 4), "tok");
    ck(cudaMalloc(&d_slot, 16 * 8), "slot");
    ck(cudaMalloc(&d_hist, 16 * 4), "hist");
    std::vector<int32_t> map((size_t) max_n);
    for (int i = 0; i < max_n; ++i) map[(size_t) i] = 3 * i + 1;
    ck(cudaMemcpy(d_map, map.data(), map.size() * 4, cudaMemcpyHostToDevice), "map up");
    k::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    int fail = 0;
    for (const int n : widths) {
        int bits_bad = 0, cpu_id_bad = 0, se_bad = 0;
        double max_rel = 0.0;
        std::vector<float> l((size_t) n);
        for (int tr = 0; tr < trials; ++tr) {
            const int kind = tr % 4;   // 0 plain, 1 masked entries, 2 ties at the maximum, 3 every entry masked
            for (auto& v : l) v = 3.0f * nd(rng);
            if (kind == 1)
                for (int i = 0; i < n; ++i) if (rng() % 5 == 0) l[(size_t) i] = -INFINITY;
            if (kind == 2) {
                const float top = 20.0f;
                for (int c = 0; c < 4; ++c) l[(size_t) (rng() % (unsigned) n)] = top;
            }
            if (kind == 3) std::fill(l.begin(), l.end(), -INFINITY);
            // on s: a pageable copy can still be landing when cudaMemcpy returns, and s (non-blocking) does not wait for it
            ck(cudaMemcpyAsync(d_l, l.data(), (size_t) n * 4, cudaMemcpyHostToDevice, s), "l up");
            const bool use_map = (tr & 1) != 0;
            // the three kernels
            k::sample_tokens(d_l, 1, n, nullptr, 0, sp, d_id + 1, s);
            k::row_top_prob(d_l, 1, n, d_id + 1, d_p + 1, s);
            if (use_map) k::map_ids(d_id + 1, d_map, 1, s);
            // the one launch, with a step end
            k::DraftStepEnd se;
            se.tok_dst = d_tok;
            se.out = d_slot;
            se.hist = d_hist;
            se.j = tr % 16;
            k::draft_top1(d_l, n, use_map ? d_map : nullptr, d_id, d_p, &se, s);
            ck(cudaStreamSynchronize(s), "sync");
            int32_t id[2];
            float p[2];
            ck(cudaMemcpy(id, d_id, 8, cudaMemcpyDeviceToHost), "id");
            ck(cudaMemcpy(p, d_p, 8, cudaMemcpyDeviceToHost), "p");
            bits_bad += id[0] != id[1] || std::memcmp(&p[0], &p[1], 4) != 0;
            // CPU: the lowest index of the largest value above -inf (0 when none), its softmax probability
            int best = -1;
            for (int i = 0; i < n; ++i)
                if (l[(size_t) i] > -INFINITY && (best < 0 || l[(size_t) i] > l[(size_t) best])) best = i;
            const int pick = best < 0 ? 0 : best;
            const int ref_id = use_map ? map[(size_t) pick] : pick;
            cpu_id_bad += id[0] != ref_id;
            if (best >= 0) {
                double sum = 0.0;
                for (int i = 0; i < n; ++i) sum += std::exp((double) l[(size_t) i] - (double) l[(size_t) best]);
                max_rel = std::max(max_rel, std::fabs((double) p[0] * sum - 1.0));
            }
            int32_t tok;
            uint64_t word;
            float hj;
            uint32_t pb;
            ck(cudaMemcpy(&tok, d_tok, 4, cudaMemcpyDeviceToHost), "tok");
            ck(cudaMemcpy(&word, d_slot + se.j, 8, cudaMemcpyDeviceToHost), "slot");
            ck(cudaMemcpy(&hj, d_hist + se.j, 4, cudaMemcpyDeviceToHost), "hist");
            std::memcpy(&pb, &p[0], 4);
            se_bad += tok != id[0] || word != ((uint64_t) (uint32_t) id[0] | ((uint64_t) pb << 32)) ||
                      std::memcmp(&hj, &p[0], 4) != 0;
        }
        // warm microbench: the one launch against the three kernels, 200 calls each
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        float t_one = 0.0f, t_three = 0.0f;
        for (int v = 0; v < 2; ++v) {
            for (int rep = 0; rep < 2; ++rep) {   // the first pass warms up
                cudaEventRecord(e0, s);
                for (int i = 0; i < 200; ++i) {
                    if (v == 0) {
                        k::draft_top1(d_l, n, d_map, d_id, d_p, nullptr, s);
                    } else {
                        k::sample_tokens(d_l, 1, n, nullptr, 0, sp, d_id + 1, s);
                        k::row_top_prob(d_l, 1, n, d_id + 1, d_p + 1, s);
                        k::map_ids(d_id + 1, d_map, 1, s);
                    }
                }
                cudaEventRecord(e1, s);
                ck(cudaEventSynchronize(e1), "bench");
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, e0, e1);
                (v == 0 ? t_one : t_three) = ms * 1e3f / 200.0f;
            }
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        std::printf("draft_top1 width %d, %d rows: against the three kernels %s (%d); against the CPU argmax %d differ, "
                    "probability rel diff max %.2e; step end %s (%d) | warm: one launch %.1f us, three kernels %.1f us\n",
                    n, trials, bits_bad ? "FAIL" : "bitwise", bits_bad, cpu_id_bad, max_rel,
                    se_bad ? "FAIL" : "the pick's", se_bad, t_one, t_three);
        if (bits_bad || cpu_id_bad || se_bad || max_rel > 1e-4) fail = 1;
    }
    cudaFree(d_l);
    cudaFree(d_map);
    cudaFree(d_id);
    cudaFree(d_p);
    cudaFree(d_tok);
    cudaFree(d_slot);
    cudaFree(d_hist);
    fail |= rows_end(trials, s);
    std::printf("draft_top1_parity: %s\n", fail ? "FAIL" : "OK");
    return fail;
}
