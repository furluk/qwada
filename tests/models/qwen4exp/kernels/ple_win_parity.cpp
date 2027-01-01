// tests/models/qwen4exp/kernels/ple_win_parity.cpp - native_ple_window against the verify window's per-row chain (native_gr_post,
// ple_block_projected, ple_history_advance, the history copy), bitwise, for windows of 1..7 rows, and one row of both
// against a plain CPU reference; the prompt path's batch whole and in two parts against the chain; then both forms captured as graphs and timed at T = 1..4.  Once per built shape.
//   ple_win_parity [iters]
#include "qwada/models/qwen4exp/kernels/native_gr_postops.hpp"
#include "qwada/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "qwada/models/qwen4exp/kernels/ngram.hpp"
#include "qwada/models/qwen4exp/kernels/ple.hpp"
#include "qwada/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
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
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
// a pageable copy may return before it lands and the non-blocking test stream does not wait for it: finish it here
template <typename T> void up(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up");
    ck(cudaDeviceSynchronize(), "up sync");
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
size_t ndiff(const std::vector<float>& a, const std::vector<float>& b) {
    size_t c = 0;
    for (size_t i = 0; i < a.size(); ++i) c += std::memcmp(&a[i], &b[i], 4) != 0;
    return c;
}
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
// one row of the verify window in double: native_gr_post's write, the PLE block after its projections, the history advance
void cpu_row(int N, const float* R, const float* bo, const float* inject, const float* key, const float* value,
             const float* hist, const float* nk, const float* nq, const float* nc, const std::vector<uint16_t>& conv,
             std::vector<double>& result, std::vector<double>& hist_out) {
    const int H = k::NG_HC, D = H * N, HI = k::NG_HIST;
    std::vector<double> hid((size_t) D), gated((size_t) D), norm((size_t) D);
    auto rms = [&](const double* x) {
        double ss = 0;
        for (int d = 0; d < N; ++d) ss += x[d] * x[d];
        return 1.0 / std::sqrt(ss / N + (double) k::NG_RMS_EPS);
    };
    for (int h = 0; h < H; ++h) {
        const double wgt = 2.0 * sigmoid((double) inject[h] / H);
        for (int d = 0; d < N; ++d) hid[(size_t) h * N + d] = (double) R[h * N + d] + (double) bo[d] * wgt;
        std::vector<double> kx(key + (size_t) h * N, key + (size_t) (h + 1) * N);
        const double sk = rms(kx.data()), sq = rms(hid.data() + (size_t) h * N);
        double dot = 0;
        for (int d = 0; d < N; ++d)
            dot += kx[d] * sk * nk[h * N + d] * hid[(size_t) h * N + d] * sq * nq[h * N + d];
        const double sc = dot / std::sqrt((double) N);
        const double gate = sigmoid((sc > 0 ? 1.0 : sc < 0 ? -1.0 : 0.0) * std::sqrt(std::max(std::fabs(sc), 1e-6)));
        for (int d = 0; d < N; ++d) gated[(size_t) h * N + d] = (double) value[d] * gate;
        const double sg = rms(gated.data() + (size_t) h * N);
        for (int d = 0; d < N; ++d) norm[(size_t) h * N + d] = gated[(size_t) h * N + d] * sg * nc[h * N + d];
    }
    result.assign((size_t) D, 0.0);
    hist_out.assign((size_t) D * HI, 0.0);
    for (int c = 0; c < D; ++c) {
        double sum = 0;
        for (int t = 0; t < 4; ++t) {
            const double x = t == 3 ? norm[(size_t) c] : (double) hist[(size_t) c * HI + 3 * t];
            sum += x * (double) __half2float(__ushort_as_half(conv[(size_t) c * 4 + t]));
        }
        result[(size_t) c] = hid[(size_t) c] + gated[(size_t) c] + sum * sigmoid(sum);
        for (int r = 0; r + 1 < HI; ++r) hist_out[(size_t) c * HI + r] = hist[(size_t) c * HI + r + 1];
        hist_out[(size_t) c * HI + HI - 1] = norm[(size_t) c];
    }
}
// the largest difference over the largest reference value
double rel_err(const std::vector<float>& got, const std::vector<double>& ref) {
    double worst = 0, top = 1e-30;
    for (size_t i = 0; i < ref.size(); ++i) {
        worst = std::max(worst, std::fabs((double) got[i] - ref[i]));
        top = std::max(top, std::fabs(ref[i]));
    }
    return worst / top;
}

int run_shape(int iters) {
    const int N = k::ple_n_embd(), H = k::NG_HC, D = k::ple_hc_dim(), HS = k::NG_HIST * D;
    constexpr int MT = 8;
    std::printf("-- hidden size %d\n", N);
    std::mt19937 rng(23);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto randv = [&](size_t n, float sc, float off) { std::vector<float> v(n); for (auto& x : v) x = off + sc * nd(rng); return v; };
    std::vector<uint16_t> conv(4 * (size_t) D);
    for (auto& w : conv) w = __half_as_ushort(__float2half(0.3f * nd(rng)));
    const auto h_R = randv((size_t) MT * D, 1.0f, 0.0f), h_bo = randv((size_t) MT * N, 0.5f, 0.0f),
               h_inj = randv((size_t) MT * H, 2.0f, 0.0f), h_key = randv((size_t) MT * D, 0.2f, 0.0f),
               h_val = randv((size_t) MT * N, 0.5f, 0.0f), h_hist = randv((size_t) HS, 1.0f, 0.0f),
               h_nk = randv(D, 0.1f, 1.0f), h_nq = randv(D, 0.1f, 1.0f), h_nc = randv(D, 0.1f, 1.0f);
    float *R = dalloc<float>((size_t) MT * D), *bo = dalloc<float>((size_t) MT * N), *inj = dalloc<float>((size_t) MT * H),
          *key = dalloc<float>((size_t) MT * D), *val = dalloc<float>((size_t) MT * N), *hist = dalloc<float>(HS),
          *snap = dalloc<float>((size_t) MT * HS), *nk = dalloc<float>(D), *nq = dalloc<float>(D), *nc = dalloc<float>(D),
          *win = dalloc<float>(2 * (size_t) MT * D);
    uint16_t* cw = dalloc<uint16_t>(4 * (size_t) D);
    up(bo, h_bo); up(inj, h_inj); up(key, h_key); up(val, h_val); up(nk, h_nk); up(nq, h_nq); up(nc, h_nc); up(cw, conv);
    void* scratch = nullptr;
    ck(cudaMalloc(&scratch, k::ple_block_scratch_bytes() + (size_t) D * 4 + 256), "scratch");
    float* normalized = (float*) ((uint8_t*) scratch + k::ple_block_scratch_bytes());
    k::PleWeights w;
    w.norm_key = nk; w.norm_query = nq; w.norm_conv = nc; w.conv1d_f16 = cw;
    cudaStream_t st;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");

    auto reference = [&](int T) {   // the verify window's per-row chain
        for (int t = 0; t < T; ++t) {
            float* Rt = R + (size_t) t * D;
            k::native_gr_post(Rt, bo + (size_t) t * N, inj + (size_t) t * H, Rt, N, H, st);
            k::PleOut po;
            po.normalized = normalized;
            po.result = Rt;
            k::ple_block_projected(key + (size_t) t * D, val + (size_t) t * N, Rt, hist, w, po, scratch, st);
            k::ple_history_advance(hist, normalized, st);
            ck(cudaMemcpyAsync(snap + (size_t) t * HS, hist, (size_t) HS * 4, cudaMemcpyDeviceToDevice, st), "snap");
        }
    };
    auto fused = [&](int T) {
        k::PleWindowArgs a;
        a.R = R; a.block_out = bo; a.inject = inj; a.key = key; a.value = val; a.history = hist; a.hist_snap = snap;
        a.scratch = win; a.T = T;
        k::native_ple_window(a, w, st);
    };
    auto reset = [&] {
        ck(cudaDeviceSynchronize(), "sync");
        up(R, h_R); up(hist, h_hist);
        ck(cudaMemsetAsync(snap, 0, (size_t) MT * HS * 4, st), "memset");
        ck(cudaStreamSynchronize(st), "sync");
    };
    int fail = 0;
    for (int T = 1; T <= MT; ++T) {
        std::vector<float> out[2][3];
        for (int v = 0; v < 2; ++v) {
            reset();
            if (v == 0) reference(T); else fused(T);
            ck(cudaStreamSynchronize(st), "sync");
            out[v][0] = down(R, (size_t) T * D);
            out[v][1] = down(hist, HS);
            out[v][2] = down(snap, (size_t) T * HS);
        }
        const size_t d0 = ndiff(out[0][0], out[1][0]), d1 = ndiff(out[0][1], out[1][1]), d2 = ndiff(out[0][2], out[1][2]);
        std::printf("T=%d  result %zu  history %zu  snapshots %zu  differing values%s\n", T, d0, d1, d2,
                    d0 + d1 + d2 ? "  DIFF" : "");
        fail += d0 + d1 + d2 != 0;
        for (int j = 0; j < 3 && T == 2; ++j)
            for (size_t i = 0; i < out[0][j].size(); ++i)
                if (std::memcmp(&out[0][j][i], &out[1][j][i], 4) != 0) {
                    std::printf("   first diff of %d at %zu: %.9g vs %.9g\n", j, i, out[0][j][i], out[1][j][i]);
                    break;
                }
    }
    // one row of each form against the CPU reference
    {
        std::vector<double> ref_r, ref_h;
        cpu_row(N, h_R.data(), h_bo.data(), h_inj.data(), h_key.data(), h_val.data(), h_hist.data(), h_nk.data(),
                h_nq.data(), h_nc.data(), conv, ref_r, ref_h);
        for (int v = 0; v < 2; ++v) {
            reset();
            if (v == 0) reference(1); else fused(1);
            ck(cudaStreamSynchronize(st), "sync");
            const double er = rel_err(down(R, (size_t) D), ref_r), eh = rel_err(down(hist, HS), ref_h);
            const bool ok = er < 1e-5 && eh < 1e-5;
            std::printf("CPU reference, %s: result %.2e  history %.2e  (relative to the largest value)%s\n",
                        v == 0 ? "per-row chain" : "window", er, eh, ok ? "" : "  FAIL");
            fail += !ok;
        }
    }
    // segments of different sequences (a batch window): each segment over its own history equals the window of that
    // segment alone; every split of T rows, one-row segments included
    {
        const auto h_hists = randv((size_t) MT * HS, 1.0f, 0.0f);
        float* hists = dalloc<float>((size_t) MT * HS);
        float* hsnap = dalloc<float>((size_t) MT * HS);
        k::SegRow* dseg = dalloc<k::SegRow>(MT);
        for (int T = 1; T <= MT; ++T) {
            for (int trial = 0; trial < 12; ++trial) {
                std::vector<int> lens;
                for (int left = T; left > 0;) {
                    const int n = trial == 0 ? 1 : 1 + (int) (rng() % (unsigned) left);
                    lens.push_back(n);
                    left -= n;
                }
                std::vector<k::SegRow> tab((size_t) T);
                for (size_t s2 = 0, r0 = 0; s2 < lens.size(); r0 += (size_t) lens[s2], ++s2)
                    for (int j = 0; j < lens[s2]; ++j) {
                        k::SegRow& e = tab[r0 + (size_t) j];
                        std::memset(&e, 0, sizeof e);
                        e.row0 = (int32_t) r0; e.j = j; e.n = lens[s2]; e.n_keep = lens[s2];
                    }
                std::vector<float> out[2][3];
                for (int v = 0; v < 2; ++v) {
                    ck(cudaDeviceSynchronize(), "sync");
                    up(R, h_R); up(hists, h_hists); up(dseg, tab);
                    ck(cudaMemsetAsync(hsnap, 0, (size_t) MT * HS * 4, st), "memset");
                    ck(cudaStreamSynchronize(st), "sync");
                    if (v == 0) {
                        for (size_t s2 = 0, r0 = 0; s2 < lens.size(); r0 += (size_t) lens[s2], ++s2) {
                            k::PleWindowArgs a;
                            a.R = R + r0 * D; a.block_out = bo + r0 * N; a.inject = inj + r0 * H;
                            a.key = key + r0 * D; a.value = val + r0 * N; a.history = hists + r0 * HS;
                            a.hist_snap = hsnap + r0 * HS; a.scratch = win; a.T = lens[s2];
                            k::native_ple_window(a, w, st);
                        }
                    } else {
                        k::PleWindowArgs a;
                        a.R = R; a.block_out = bo; a.inject = inj; a.key = key; a.value = val; a.history = hists;
                        a.hist_snap = hsnap; a.scratch = win; a.T = T; a.segs = dseg;
                        k::native_ple_window(a, w, st);
                    }
                    ck(cudaStreamSynchronize(st), "sync");
                    out[v][0] = down(R, (size_t) T * D);
                    // the histories held at each segment's first row
                    std::vector<float> hh = down(hists, (size_t) T * HS), sn = down(hsnap, (size_t) T * HS), keep;
                    for (size_t s2 = 0, r0 = 0; s2 < lens.size(); r0 += (size_t) lens[s2], ++s2)
                        keep.insert(keep.end(), hh.begin() + (long) (r0 * HS), hh.begin() + (long) ((r0 + 1) * HS));
                    out[v][1] = keep;
                    out[v][2] = sn;
                }
                const size_t d0 = ndiff(out[0][0], out[1][0]), d1 = ndiff(out[0][1], out[1][1]), d2 = ndiff(out[0][2], out[1][2]);
                if (d0 + d1 + d2 != 0 || trial == 0 || trial == 11) {
                    std::printf("segments T=%d [", T);
                    for (int n : lens) std::printf(" %d", n);
                    std::printf(" ]  result %zu  history %zu  snapshots %zu  differing values%s\n", d0, d1, d2,
                                d0 + d1 + d2 ? "  DIFF" : "");
                }
                fail += d0 + d1 + d2 != 0;
            }
        }
    }
    // the prompt path's batch, whole and in two parts: rows, and the history at the cut and at the end
    {
        constexpr int T = 8;
        float *qn = dalloc<float>((size_t) T * D), *gated = dalloc<float>((size_t) T * D), *gate = dalloc<float>((size_t) T * H);
        reset();
        for (int t = 0; t < T; ++t) k::native_gr_post(R + (size_t) t * D, bo + (size_t) t * N, inj + (size_t) t * H, R + (size_t) t * D, N, H, st);
        ck(cudaStreamSynchronize(st), "sync");
        const auto hidden = down(R, (size_t) T * D);
        reset();
        reference(T);
        ck(cudaStreamSynchronize(st), "sync");
        const auto want = down(R, (size_t) T * D), snaps = down(snap, (size_t) T * HS);
        for (const int cut : {0, 1, 3, 7}) {
            reset();
            up(R, hidden);
            size_t d0 = 0, d1 = 0;
            for (int at = 0, rows = cut > 0 ? cut : T; at < T; at += rows, rows = T - at) {
                k::native_ple_postops_batch(key + (size_t) at * D, R + (size_t) at * D, val + (size_t) at * N, hist, w, qn, gated, gate, rows, st);
                ck(cudaStreamSynchronize(st), "sync");
                const auto end = snaps.begin() + (long) ((size_t) (at + rows) * HS);
                d1 += ndiff(std::vector<float>(end - (long) HS, end), down(hist, HS));
            }
            d0 = ndiff(want, down(R, (size_t) T * D));
            up(key, h_key);   // normalized in place
            std::printf("prompt batch of %d, parted at %d: result %zu  history %zu  differing values%s\n", T, cut, d0, d1, d0 + d1 ? "  DIFF" : "");
            fail += d0 + d1 != 0;
        }
        for (float* p : {qn, gated, gate}) cudaFree(p);
    }
    // microbench: each form captured once per T, replayed
    for (int T = 1; T <= 4; ++T) {
        float ms[2];
        for (int v = 0; v < 2; ++v) {
            reset();
            cudaGraph_t g;
            cudaGraphExec_t ge;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
            if (v == 0) reference(T); else fused(T);
            ck(cudaStreamEndCapture(st, &g), "end capture");
            ck(cudaGraphInstantiate(&ge, g, 0), "instantiate");
            for (int i = 0; i < 20; ++i) cudaGraphLaunch(ge, st);
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            cudaEventRecord(e0, st);
            for (int i = 0; i < iters; ++i) cudaGraphLaunch(ge, st);
            cudaEventRecord(e1, st);
            ck(cudaEventSynchronize(e1), "bench");
            cudaEventElapsedTime(&ms[v], e0, e1);
            cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
        }
        std::printf("bench: T=%d  per-row chain %.2f us  window %.2f us\n", T, 1000.0f * ms[0] / iters, 1000.0f * ms[1] / iters);
    }
    // microbench: an 8-row window split into segments, one segment-table call vs one call per segment
    for (const std::vector<int>& lens : std::vector<std::vector<int>>{{1, 1, 1, 1, 1, 1, 1, 1}, {2, 2, 2, 2}, {4, 4}, {8}}) {
        const int T = 8;
        std::vector<k::SegRow> tab((size_t) T);
        for (size_t s2 = 0, r0 = 0; s2 < lens.size(); r0 += (size_t) lens[s2], ++s2)
            for (int j = 0; j < lens[s2]; ++j) {
                k::SegRow& e = tab[r0 + (size_t) j];
                std::memset(&e, 0, sizeof e);
                e.row0 = (int32_t) r0; e.j = j; e.n = lens[s2]; e.n_keep = lens[s2];
            }
        k::SegRow* dseg = dalloc<k::SegRow>(T);
        up(dseg, tab);
        float* hists = dalloc<float>((size_t) T * HS);
        float* hsnap = dalloc<float>((size_t) T * HS);
        float ms[2];
        for (int v = 0; v < 2; ++v) {
            cudaGraph_t g;
            cudaGraphExec_t ge;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
            if (v == 0) {
                for (size_t s2 = 0, r0 = 0; s2 < lens.size(); r0 += (size_t) lens[s2], ++s2) {
                    k::PleWindowArgs a;
                    a.R = R + r0 * D; a.block_out = bo + r0 * N; a.inject = inj + r0 * H; a.key = key + r0 * D;
                    a.value = val + r0 * N; a.history = hists + r0 * HS; a.hist_snap = hsnap + r0 * HS; a.scratch = win;
                    a.T = lens[s2];
                    k::native_ple_window(a, w, st);
                }
            } else {
                k::PleWindowArgs a;
                a.R = R; a.block_out = bo; a.inject = inj; a.key = key; a.value = val; a.history = hists;
                a.hist_snap = hsnap; a.scratch = win; a.T = T; a.segs = dseg;
                k::native_ple_window(a, w, st);
            }
            ck(cudaStreamEndCapture(st, &g), "end capture");
            ck(cudaGraphInstantiate(&ge, g, 0), "instantiate");
            for (int i = 0; i < 20; ++i) cudaGraphLaunch(ge, st);
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            cudaEventRecord(e0, st);
            for (int i = 0; i < iters; ++i) cudaGraphLaunch(ge, st);
            cudaEventRecord(e1, st);
            ck(cudaEventSynchronize(e1), "bench");
            cudaEventElapsedTime(&ms[v], e0, e1);
            cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
        }
        std::printf("bench: 8 rows in %zu segments  per-segment calls %.2f us  one segment-table call %.2f us\n",
                    lens.size(), 1000.0f * ms[0] / iters, 1000.0f * ms[1] / iters);
    }
    return fail;
}
}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 500;
    int fail = 0;
    for (int i = 0; i < qwada::models::qwen4exp::kShapeCount; ++i) {
        qwada::models::qwen4exp::active_shape_index_ref() = i;
        fail += run_shape(iters);
    }
    std::printf("%s\n", fail ? "PLE WINDOW PARITY FAILED" : "PLE WINDOW PARITY OK (bitwise, and near the CPU reference)");
    return fail ? 1 : 0;
}
