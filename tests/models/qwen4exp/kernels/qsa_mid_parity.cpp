// tests/models/qwen4exp/kernels/qsa_mid_parity.cpp - qsa_qproj_half against dense_tc and a CPU reference.
//
//     qsa_mid_parity [--exclusive-cuda] [--qproj] [--bench]
//
// The QSA query projection's shape at each model shape (n_embd inputs, 256 query + 256 gate rows per head) for each
// format dense_tc takes there, random blocks (fp16 scales rewritten as normal values), activations quantized to q8_1 once.  Checks:
//   - the query half then the gate half (on the launcher's grids, 64, 48, 33, 32 and 1 blocks) give dense_tc's output bit for
//     bit, T = 1..8, and each half writes only its own rows;
//   - the single-token halves give the same output on independent streams;
//   - --qproj selects the two pack shapes with frozen hashes and rotated inputs across every window width;
//   - the error of both against a double reference over the dequantized weights and the q8_1 columns.
// --bench: dense_tc, the query half and the gate half on the launcher's grids, per T, timed as CUDA graphs over enough
// distinct weight copies to exceed L2.
#include "../../../exclusive_cuda.hpp"
#include "qwada/core/graph.hpp"
#include "qwada/ggml/ggml.h"
#include "qwada/models/qwen4exp/kernels/dense_tc.hpp"
#include "qwada/kernels/native_mmvq.hpp"
#include "qwada/kernels/pdl.hpp"
#include "qwada/models/qwen4exp/kernels/qsa_mid.hpp"
#include "qwada/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>
#include "qwada/cuda_target.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = qwada::kernels;

namespace {

struct Case {
    const char* name;
    int type, block_bytes, scale_at[2];
};
const Case CASES[] = {
    {"Q6_K", 14, 210, {208, -1}}, {"Q8_0", 8, 34, {0, -1}},   {"Q4_K", 12, 144, {0, 2}}, {"Q5_K", 13, 176, {0, 2}},
    {"IQ4_XS", 23, 136, {0, -1}}, {"Q3_K", 11, 110, {108, -1}}, {"Q2_0", 42, 18, {0, -1}},
};
constexpr int TM = 8;

struct Geo {
    const char* name;
    int nin, nout;
};
namespace Q4 = qwada::models::qwen4exp;
const Geo GEOS[] = {{"Flash-Next", Q4::kFlash.embd, Q4::kFlash.heads * 512}, {"A3B", Q4::kA3b.embd, Q4::kA3b.heads * 512}};

bool pack_projection(const Case& c, const Geo& geo) {
    return (geo.nin == Q4::kFlash.embd && c.type == 14) || (geo.nin == Q4::kA3b.embd && c.type == 8);
}

uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
double h2d(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e == 0 ? std::ldexp((double) m, -24) : std::ldexp((double) (1024 + m), e - 25);
    return (h >> 15) ? -v : v;
}

// Reuse every quantized column at every position, including all eight single-token calls.
bool check_positions(const Case& c, const Geo& geo, cudaStream_t s, const void* w, void* xq, float* y,
                     std::vector<uint8_t>& columns, const std::vector<float>& ref) {
    const std::size_t stride = columns.size() / TM;
    std::vector<float> got(ref.size());
    uint64_t hash = 14695981039346656037ull;
    bool exact = true;
    double maxabs = 0, maxref = 0;
    for (int shift = 0; shift < TM; ++shift) {
        for (int T = 1; T <= TM; ++T) {
            const std::size_t count = (std::size_t) T * geo.nout;
            ck(cudaMemsetAsync(y, 0xff, count * sizeof(float), s), "clear positions");
            k::qsa_qproj_half(c.type, w, xq, y, geo.nin, geo.nout, T, 0, 0, s);
            k::qsa_qproj_half(c.type, w, xq, y, geo.nin, geo.nout, T, 1, k::qsa_gate_launch(c.type, geo.nin, T).blocks, s);
            ck(cudaMemcpyAsync(got.data(), y, count * sizeof(float), cudaMemcpyDeviceToHost, s), "positions");
            ck(cudaStreamSynchronize(s), "positions");
            for (int j = 0; j < T; ++j) {
                const float* a = got.data() + j * geo.nout;
                const float* b = ref.data() + (j + shift) % TM * geo.nout;
                exact &= !std::memcmp(a, b, geo.nout * sizeof(float));
                for (int r = 0; r < geo.nout; ++r) {
                    exact &= std::isfinite(a[r]);
                    maxabs = std::max(maxabs, std::fabs((double) a[r] - b[r]));
                    maxref = std::max(maxref, std::fabs((double) b[r]));
                }
            }
            if (T == 1) {
                const auto* bytes = reinterpret_cast<const uint8_t*>(got.data());
                for (std::size_t i = 0; i < count * sizeof(float); ++i) hash = (hash ^ bytes[i]) * 1099511628211ull;
            }
        }
        std::rotate(columns.begin(), columns.begin() + stride, columns.end());
        ck(cudaMemcpyAsync(xq, columns.data(), columns.size(), cudaMemcpyHostToDevice, s), "rotate columns");
    }
    ck(cudaStreamSynchronize(s), "restore columns");
    const uint64_t expected = c.type == 8 ? 0x4d8e19546e8d860aull : 0x4babe354bc5b9608ull;
    const bool ok = exact && maxref > 0 && hash == expected;
    std::printf("%-10s %-7s positions vs dense_tc %s, max abs %.6e, max abs / max ref %.6e, hash %016llx  %s\n",
                geo.name, c.name, exact ? "bitwise" : "DIFF", maxabs, maxabs / maxref,
                (unsigned long long) hash, ok ? "PASS" : "FAIL");
    return ok;
}

int run_case(const Case& c, const Geo& geo, cudaStream_t s, bool bench) {
    const int NIN = geo.nin, NOUT = geo.nout;
    int fails = 0;
    std::mt19937 rng(4242u + (unsigned) c.type * 17u);
    const std::size_t wbytes = k::native_mmvq_weight_bytes(c.type, NIN, NOUT);
    std::vector<uint8_t> w(wbytes);
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    for (std::size_t q = 0; q < wbytes / (std::size_t) c.block_bytes; ++q)
        for (int at : c.scale_at)
            if (at >= 0) {
                const uint16_t h = sane_half(rng);
                std::memcpy(&w[q * (std::size_t) c.block_bytes + (std::size_t) at], &h, 2);
            }
    std::vector<float> x((std::size_t) TM * NIN);
    const bool pack = pack_projection(c, geo);
    if (pack) {
        // Use fixed random bits for reproducible hashes across standard libraries.
        for (auto& v : x) v = (int(rng() & 0xffffu) - 32768) * (1.f / 16384.f);
    } else {
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : x) v = nd(rng);
    }
    const std::size_t qcol = k::native_q8_1_bytes(NIN, 1);
    void *dw = nullptr, *xq = nullptr;
    float *dx = nullptr, *yref = nullptr, *yh = nullptr;
    const std::size_t ybytes = (std::size_t) TM * NOUT * 4;
    ck(cudaMalloc(&dw, wbytes), "malloc");
    ck(cudaMalloc(&xq, qcol * TM), "malloc");
    ck(cudaMalloc(&dx, x.size() * 4), "malloc");
    ck(cudaMalloc(&yref, ybytes), "malloc");
    ck(cudaMalloc(&yh, ybytes), "malloc");
    ck(cudaMemcpyAsync(dw, w.data(), wbytes, cudaMemcpyHostToDevice, s), "up");
    ck(cudaMemcpyAsync(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice, s), "up");
    k::native_quantize_q8_1(dx, xq, NIN, TM, s);
    ck(cudaStreamSynchronize(s), "quantize");
    if (!k::qsa_qproj_half_supported(c.type, dw, NIN, NOUT)) {
        std::printf("%-10s %-7s not taken by the halves (dense_tc does not tile this shape)\n", geo.name, c.name);
        cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(yref); cudaFree(yh);
        return -1;
    }
    // the double reference: dequantized rows times the q8_1 columns' values
    std::vector<uint8_t> hq(qcol * TM);
    ck(cudaMemcpy(hq.data(), xq, hq.size(), cudaMemcpyDeviceToHost), "down");
    std::vector<double> xd((std::size_t) TM * NIN);
    for (int j = 0; j < TM; ++j)
        for (int b = 0; b < NIN / 32; ++b) {
            const uint8_t* blk = &hq[j * qcol + (std::size_t) b * 36];
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            for (int e = 0; e < 32; ++e) xd[(std::size_t) j * NIN + b * 32 + e] = h2d(dh) * (double) (int8_t) blk[4 + e];
        }
    const auto* tr = ggml_get_type_traits((ggml_type) c.type);
    const std::size_t rb = wbytes / NOUT;
    std::vector<double> ycpu((std::size_t) TM * NOUT);
    {
        std::vector<float> row(NIN);
        for (int r = 0; r < NOUT; ++r) {
            tr->to_float(&w[(std::size_t) r * rb], row.data(), NIN);
            for (int j = 0; j < TM; ++j) {
                double acc = 0;
                for (int e = 0; e < NIN; ++e) acc += (double) row[e] * xd[(std::size_t) j * NIN + e];
                ycpu[(std::size_t) j * NOUT + r] = acc;
            }
        }
    }
    double worst_ref = 0, worst_half = 0, worst_abs = 0, maxref = 0;
    for (int T = 1; T <= TM; ++T) {
        ck(cudaMemsetAsync(yref, 0, ybytes, s), "memset");
        k::dense_tc(c.type, dw, xq, yref, NIN, NOUT, T, s);
        std::vector<float> ref((std::size_t) T * NOUT);
        ck(cudaMemcpyAsync(ref.data(), yref, ref.size() * 4, cudaMemcpyDeviceToHost, s), "down");
        ck(cudaStreamSynchronize(s), "dense_tc");
        if (pack && T == TM && !check_positions(c, geo, s, dw, xq, yh, hq, ref)) ++fails;
        if (T == 1) {
            cudaStream_t gate;
            ck(cudaStreamCreateWithFlags(&gate, cudaStreamNonBlocking), "gate stream");
            ck(cudaMemsetAsync(yh, 0xff, ybytes, s), "memset");
            ck(cudaStreamSynchronize(s), "clear both halves");
            k::qsa_qproj_half(c.type, dw, xq, yh, NIN, NOUT, T, 0, 0, s);
            k::qsa_qproj_half(c.type, dw, xq, yh, NIN, NOUT, T, 1, k::qsa_gate_launch(c.type, NIN, T).blocks, gate);
            ck(cudaStreamSynchronize(gate), "gate half");
            ck(cudaStreamDestroy(gate), "gate stream");
            std::vector<float> got(ref.size());
            ck(cudaMemcpyAsync(got.data(), yh, got.size() * 4, cudaMemcpyDeviceToHost, s), "down");
            ck(cudaStreamSynchronize(s), "concurrent halves");
            if (std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) != 0) {
                ++fails;
                std::printf("%-10s %-7s: concurrent halves differ from dense_tc\n", geo.name, c.name);
            }
        }
        for (const int blocks : {0, 64, 48, 33, 32, 1}) {   // 0: the launcher's own grid (every SM, the gate share)
            std::vector<float> got((std::size_t) TM * NOUT);
            for (int half : {0, 1}) {
                const uint32_t untouched = 0xffffffffu;
                ck(cudaMemsetAsync(yh, 0xff, ybytes, s), "clear half");
                k::qsa_qproj_half(c.type, dw, xq, yh, NIN, NOUT, T, half, blocks, s);
                ck(cudaMemcpyAsync(got.data(), yh, ybytes, cudaMemcpyDeviceToHost, s), "half output");
                ck(cudaStreamSynchronize(s), "half");
                std::size_t wrong_rows = 0, diff = 0;
                for (std::size_t i = 0; i < got.size(); ++i) {
                    if (i >= ref.size() || (int) (i % 512) / 256 != half) {
                        wrong_rows += std::memcmp(&got[i], &untouched, sizeof(float)) != 0;
                        continue;
                    }
                    diff += !std::isfinite(got[i]) || std::memcmp(&got[i], &ref[i], sizeof(float)) != 0;
                    if (blocks != 0) continue;
                    const double cr = ycpu[i], sc = std::max(1.0, std::fabs(cr));
                    worst_ref = std::max(worst_ref, std::fabs((double) ref[i] - cr) / sc);
                    const double delta = std::fabs((double) got[i] - cr);
                    worst_half = std::max(worst_half, delta / sc);
                    worst_abs = std::max(worst_abs, delta);
                    maxref = std::max(maxref, std::fabs(cr));
                }
                if (wrong_rows || diff) {
                    ++fails;
                    std::printf("%-10s %-7s T %d blocks %3d half %d: FAIL (%zu outputs differ from dense_tc, %zu stray writes)\n",
                                geo.name, c.name, T, blocks, half, diff, wrong_rows);
                }
            }
        }
    }
    if (pack && !(maxref > 0 && worst_abs < 1e-4 * maxref)) ++fails;
    std::printf("%-10s %-7s halves vs dense_tc: %s (T 1..8, grids own/64/48/33/32/1); vs the double reference: "
                "dense_tc %.3g, halves %.3g (max |d| / max(1, |ref|)), max abs %.6e, max abs / max ref %.6e\n",
                geo.name, c.name, fails ? "FAIL" : "bitwise", worst_ref, worst_half, worst_abs, worst_abs / maxref);
    if (bench) {
        // copies of the weights past the L2, one per launch in turn
        int dev = 0, l2 = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
        const int ncopy = (int) std::max<std::size_t>(4, (std::size_t) 3 * (std::size_t) l2 / wbytes + 2);
        std::vector<void*> cw(ncopy);
        for (auto& p : cw) {
            ck(cudaMalloc(&p, wbytes), "malloc");
            ck(cudaMemcpyAsync(p, dw, wbytes, cudaMemcpyDeviceToDevice, s), "copy");
        }
        ck(cudaStreamSynchronize(s), "weight copies");
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "start event");
        ck(cudaEventCreate(&e1), "stop event");
        const double gb = (double) wbytes / 2 / 1e9;
        constexpr int warm = 20, reps = 40;
        std::printf("   %d independent weights per graph, %d warm-ups and %d timed replays per arm\n", ncopy, warm, reps);
        for (int T = 1; T <= TM; ++T) {
            float ms[3] = {0, 0, 0};
            for (int arm = 0; arm < 3; ++arm) {
                cudaGraph_t g;
                cudaGraphExec_t ge;
                ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture");
                for (int i = 0; i < ncopy; ++i) {
                    k::PdlScope pdl(true, i == 0);
                    if (arm == 0) k::dense_tc(c.type, cw[i], xq, yref, NIN, NOUT, T, s);
                    else k::qsa_qproj_half(c.type, cw[i], xq, yh, NIN, NOUT, T, arm - 1,
                                           arm == 2 ? k::qsa_gate_launch(c.type, NIN, T).blocks : 0, s);
                }
                ck(cudaStreamEndCapture(s, &g), "capture end");
                qwada::core::prefer_shared_carveout(g);
                ck(cudaGraphInstantiate(&ge, g, 0), "instantiate");
                for (int r = 0; r < warm; ++r) ck(cudaGraphLaunch(ge, s), "warm");
                ck(cudaStreamSynchronize(s), "warm");
                std::vector<float> samples(reps);
                for (float& sample : samples) {
                    ck(cudaEventRecord(e0, s), "start");
                    ck(cudaGraphLaunch(ge, s), "replay");
                    ck(cudaEventRecord(e1, s), "stop");
                    ck(cudaEventSynchronize(e1), "time");
                    ck(cudaEventElapsedTime(&sample, e0, e1), "elapsed");
                }
                std::sort(samples.begin(), samples.end());
                ms[arm] = (samples[reps / 2 - 1] + samples[reps / 2]) / (2.f * ncopy);
                cudaGraphExecDestroy(ge);
                cudaGraphDestroy(g);
            }
            std::printf("   bench %-10s %-7s T %d: dense_tc %6.3f us (%5.1f GB/s) | query half %6.3f us (%5.1f GB/s) | gate half %6.3f us (%5.1f GB/s)\n",
                        geo.name, c.name, T, 1e3 * ms[0], 2 * gb / ms[0] * 1e3, 1e3 * ms[1], gb / ms[1] * 1e3, 1e3 * ms[2], gb / ms[2] * 1e3);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        for (auto p : cw) cudaFree(p);
    }
    cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(yref); cudaFree(yh);
    return fails;
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false, exclusive = false, qproj = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--bench") bench = true;
        else if (arg == "--exclusive-cuda") exclusive = true;
        else if (arg == "--qproj") qproj = true;
        else {
            std::printf("usage: qsa_mid_parity [--exclusive-cuda] [--qproj] [--bench]\n");
            return 2;
        }
    }
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
        std::printf("qsa_mid_parity: no CUDA device\n");
        return 77;
    }
    cudaDeviceProp pr;
    cudaGetDeviceProperties(&pr, 0);
    if (!qwada::cuda_target::supports(pr.major, pr.minor)) {
        std::printf("qsa_mid_parity: needs compute capability 8.9 or 8.6\n");
        return 77;
    }
    if (exclusive && !qwada::test::claim_cuda()) return 2;
    cudaStream_t s;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    int fails = 0, tested = 0;
    for (const Geo& geo : GEOS)
        for (const Case& c : CASES) {
            if (qproj && !pack_projection(c, geo)) continue;
            const int rc = run_case(c, geo, s, bench && (c.type == 14 || c.type == 8));
            if (rc < 0) continue;
            ++tested;
            fails += rc;
        }
    cudaStreamDestroy(s);
    if (!tested) return 77;
    std::printf("qsa_mid_parity: %s\n", fails ? "FAIL" : "OK (bitwise)");
    return fails ? 1 : 0;
}
