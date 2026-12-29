// tests/kernels/cpu/pool_native_test.cpp - the pool's multi-token native path against a serial reference.
//
//     build/pool_native_test [--bench]
//
// Whether workers take row ranges or whole experts, every output row must be bitwise what one thread
// computes alone (the gate/up rows, the intermediate's
// quantization, the down rows).  The check runs the formats of the i-quant and NVFP4 packs on random blobs, 1 to 130
// experts (more than the pool's buffers too), 1 to 8 tokens per expert, at several active worker counts, with a
// pause longer than the workers' spin in the middle, and through the two halves (start/finish) with the pool
// quantizing the activations itself, all of it once more on a pool with the L3 shares (one claim list per L3 cache),
// and fails on the first differing word or untouched output.
// `--bench` prints the time and rate of one layer of 15 experts.
#include "qwada/models/qwen4exp/geometry.hpp"
#include "qwada/ggml/ggml.h"
#include "qwada/kernels/cpu/expert.hpp"
#include "qwada/kernels/cpu/expert_layout.hpp"
#include "qwada/kernels/cpu/native_expert.hpp"
#include "qwada/kernels/cpu/pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace cpu = qwada::kernels::cpu;

namespace {

constexpr int H = cpu::H, FF = cpu::FF, MAXT = cpu::MAXT;
constexpr int kBlobs = 48;   // distinct blobs per format; experts index into them

// NVFP4: rows quantized from random values with a spread of block scales, and the blob's FP32 scale tail.
void fill_nvfp4_blob(uint8_t* p, const cpu::NativeFmt& f, uint64_t seed) {
    std::mt19937 rng((uint32_t) seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ex(-6.f, 2.f), ts(0.004f, 0.03f);
    const auto* tr = ggml_get_type_traits(GGML_TYPE_NVFP4);
    std::vector<float> row((size_t) std::max(f.n_embd, f.n_ff));
    auto fill = [&](uint8_t* dst, int rows, int cols, size_t row_bytes) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; c += 16) {
                const float m = std::exp2(ex(rng));
                for (int j = 0; j < 16; ++j) row[(size_t) (c + j)] = nd(rng) * m;
            }
            tr->from_float_ref(row.data(), dst + (size_t) r * row_bytes, cols);
        }
    };
    fill(p, 2 * FF, (int) f.n_embd, f.gu_row);
    fill(p + f.down_off, H, (int) f.n_ff, f.d_row);
    const float tail[4] = {ts(rng), ts(rng), ts(rng), 0.f};
    std::memcpy(p + f.bytes - cpu::kNvfp4Tail, tail, sizeof tail);
}

// Random bytes with a valid small fp16 scale at the start of every block of the gate/up and down parts.
void fill_blob(uint8_t* p, const cpu::NativeFmt& f, uint64_t seed) {
    if (f.gu_type == GGML_TYPE_NVFP4) { fill_nvfp4_blob(p, f, seed); return; }
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i + 8 <= f.bytes; i += 8) {
        const uint64_t v = rng();
        std::memcpy(p + i, &v, 8);
    }
    auto scales = [&](size_t off, size_t len, int type) {
        const size_t bs = ggml_type_size((ggml_type) type);
        for (size_t b = 0; b + bs <= len; b += bs) {
            const uint16_t d = (uint16_t) (0x2800 + (p[off + b] & 0xff));
            std::memcpy(p + off + b, &d, 2);
        }
    };
    scales(0, 2 * f.up_off, f.gu_type);
    scales(f.down_off, f.bytes - f.down_off, f.d_type);
}

struct Format {
    int gu, d;
    cpu::NativeFmt f;
    std::vector<std::vector<uint8_t>> blobs;
    std::vector<std::vector<float>> x;        // one input row per token slot
    std::vector<std::vector<uint8_t>> nact;   // its gate/up activation
    std::vector<cpu::ActQ> actq;              // the same inputs for a Q2_0 gate/up
};

// One expert for `nt` tokens on a single thread: the definition of the right answer.
void serial_expert(const Format& fm, const uint8_t* blob, int nt, float* const* out) {
    const cpu::NativeFmt& f = fm.f;
    alignas(64) float ff[MAXT][FF];
    float* ffp[MAXT];
    const void* act[MAXT];
    for (int t = 0; t < nt; ++t) { ffp[t] = ff[t]; act[t] = fm.nact[(size_t) t].data(); }
    if (cpu::q2_native_kernels(f.gu_type)) {
        alignas(64) float gate[MAXT][FF], up[MAXT][FF];
        float *gp[MAXT], *upp[MAXT];
        const cpu::ActQ* ap[MAXT];
        for (int t = 0; t < nt; ++t) { gp[t] = gate[t]; upp[t] = up[t]; ap[t] = &fm.actq[(size_t) t]; }
        const int nbk = (int) (f.n_embd / 64);
        cpu::q2_rows_any(blob, f.gu_row, nbk, ap, nt, gp, 0, FF);
        cpu::q2_rows_any(blob + f.up_off, f.gu_row, nbk, ap, nt, upp, 0, FF);
        for (int t = 0; t < nt; ++t)
            for (int r = 0; r < FF; ++r) ff[t][r] = (gate[t][r] / (1.f + std::exp(-gate[t][r]))) * up[t][r];
    } else {
        cpu::native_gu_rows(f, blob, act, nt, ffp, 0, FF);
    }
    if (cpu::q2_native_kernels(f.d_type)) {
        cpu::ActQ a2[MAXT];
        const cpu::ActQ* ap[MAXT];
        for (int t = 0; t < nt; ++t) { cpu::act_quant_any(ff[t], FF, a2[t]); ap[t] = &a2[t]; }
        cpu::q2_rows_any(blob + f.down_off, f.d_row, (int) (f.n_ff / 64), ap, nt, out, 0, H);
    } else {
        alignas(64) uint8_t hq[MAXT][cpu::kNativeHBytes];
        const void* hp[MAXT];
        for (int t = 0; t < nt; ++t) { cpu::native_quant_h(f, ff[t], hq[t]); hp[t] = hq[t]; }
        cpu::native_down_rows(f, blob, hp, nt, out, 0, H);
    }
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool prompt_inputs(cpu::ExpertPool& pool, const Format& fm, int n, bool sparse, bool bench) {
    const bool q2 = cpu::q2_native_kernels(fm.gu);
    std::vector<float> x((size_t) n * H);
    std::vector<char> need(n);
    std::vector<uint8_t> want((size_t) n * cpu::kNativeActBytes, 0xab), got(want);
    std::vector<cpu::ActQ> aq(n), ref(n);
    std::memset(aq.data(), 0xab, n * sizeof(cpu::ActQ));
    std::memset(ref.data(), 0xab, n * sizeof(cpu::ActQ));
    for (int t = 0; t < n; ++t) {
        const auto& row = fm.x[(size_t) t % MAXT];
        std::copy(row.begin(), row.end(), x.data() + (size_t) t * H);
        need[t] = !sparse || t % 5 == 0 || t == n - 1;
        if (!need[t]) continue;
        if (q2) cpu::act_quant_any(row.data(), H, ref[t]);
        else cpu::native_quant_act(fm.f, row.data(), want.data() + (size_t) t * cpu::kNativeActBytes);
    }
    const cpu::PromptInputs inputs{fm.f, x.data(), need.data(), n, got.data(), aq.data()};
    for (bool parallel : {false, true}) {
        std::fill(got.begin(), got.end(), 0xab);
        std::memset(aq.data(), 0xab, n * sizeof(cpu::ActQ));
        pool.quantize_prompt(inputs, parallel);
        if (got != want || std::memcmp(ref.data(), aq.data(), n * sizeof(cpu::ActQ)) != 0) {
            std::printf("MISMATCH prompt gu %d: %d rows, sparse %d, parallel %d\n", fm.gu, n, (int) sparse, (int) parallel);
            return false;
        }
        if (bench) {
            std::vector<double> us;
            for (int r = 0; r < 51; ++r) {
                const double start = now_ms();
                pool.quantize_prompt(inputs, parallel);
                us.push_back((now_ms() - start) * 1e3);
            }
            std::sort(us.begin(), us.end());
            const double median = us[us.size() / 2];
            std::printf("prompt gu %d: %d rows, %s, %.1f us, %.1f GB/s input\n", fm.gu, n,
                        parallel ? "pool" : "serial", median, x.size() * sizeof(float) / (median * 1e3));
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    if (!cpu::cpu_avx2_ok()) {
        std::printf("pool_native_test SKIPPED: this CPU lacks AVX2\n");
        return 0;
    }
    std::vector<Format> formats;
    for (auto g : {std::pair<int, int>{22, 20}, {18, 20}, {21, 20}, {23, 20}, {22, 42}, {21, 42}, {42, 20}, {42, 42}, {40, 40}}) {
        Format fm;
        fm.gu = g.first;
        fm.d = g.second;
        std::string err;
        if (!cpu::native_fmt(fm.gu, fm.d, H, FF, fm.f, err)) {
            std::printf("native_fmt(%d, %d): %s\n", fm.gu, fm.d, err.c_str());
            return 1;
        }
        fm.blobs.resize(kBlobs);
        for (int b = 0; b < kBlobs; ++b) {
            fm.blobs[(size_t) b].resize(fm.f.bytes);
            fill_blob(fm.blobs[(size_t) b].data(), fm.f, (uint64_t) fm.gu * 1000 + (uint64_t) fm.d * 100 + (uint64_t) b);
        }
        std::mt19937 rng((uint32_t) (fm.gu * 31 + fm.d));
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x(H);
        fm.nact.assign(MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
        fm.actq.resize(MAXT);
        for (int t = 0; t < MAXT; ++t) {
            for (auto& v : x) v = nd(rng);
            cpu::native_quant_act(fm.f, x.data(), fm.nact[(size_t) t].data());
            cpu::act_quant_any(x.data(), H, fm.actq[(size_t) t]);
            fm.x.push_back(x);
        }
        formats.push_back(std::move(fm));
    }

    const int hw = (int) std::thread::hardware_concurrency();
    const int W = std::max(3, std::min(15, hw - 1));
    const float kSentinel = -1.2345e30f;
    const int threshold = 2 * (W + 1);
    const int ns[] = {1, 2, 3, 7, 15, 16, threshold - 1, threshold, threshold + 1, 64, 96, 97, 130};
    int checked = 0, bad = 0;
    std::mt19937 rng(5);
    // every check once on a pool with one claim list, once on one with the L3 shares (the same pool where the
    // processor has a single L3)
    for (const bool l3 : {false, true}) {
        cpu::ExpertPool pool(W, cpu::PoolAffinity::All, l3);
        if (l3) std::printf("pool_native_test: the L3 shares: %d\n", pool.domains());
        for (const Format& fm : formats) {
            for (int n : {1, 63, 64, 65, 256, 513}) {
                for (bool sparse : {false, true}) {
                    if (!prompt_inputs(pool, fm, n, sparse, bench && l3 && n == 256 && !sparse)) ++bad;
                    ++checked;
                }
            }
            for (int n : ns) {
                std::vector<int> nts((size_t) n), idx((size_t) n);
                for (int e = 0; e < n; ++e) { nts[(size_t) e] = 1 + (int) (rng() % MAXT); idx[(size_t) e] = (int) (rng() % kBlobs); }
                std::vector<std::vector<float>> want((size_t) n * MAXT, std::vector<float>(H)), got((size_t) n * MAXT, std::vector<float>(H));
                for (int e = 0; e < n; ++e) {
                    float* o[MAXT];
                    for (int t = 0; t < nts[(size_t) e]; ++t) o[t] = want[(size_t) e * MAXT + (size_t) t].data();
                    serial_expert(fm, fm.blobs[(size_t) idx[(size_t) e]].data(), nts[(size_t) e], o);
                }
                std::vector<cpu::ExpertJobMulti> jobs((size_t) n);
                for (int e = 0; e < n; ++e) {
                    cpu::ExpertJobMulti& j = jobs[(size_t) e];
                    j.blob = fm.blobs[(size_t) idx[(size_t) e]].data();
                    j.nt = nts[(size_t) e];
                    for (int t = 0; t < j.nt; ++t) {
                        j.nact[t] = fm.nact[(size_t) t].data();
                        j.act[t] = &fm.actq[(size_t) t];
                        j.out[t] = got[(size_t) e * MAXT + (size_t) t].data();
                    }
                }
                // Switch between whole and split work on the same pool, including a short final batch.
                for (const auto& [k, whole] : {std::pair<int, bool>{W, false}, {1, false}, {2, false},
                                              {std::max(1, W / 2), false}, {W, true}, {1, true}, {W, false}}) {
                    pool.set_active_workers(k);
                    for (auto& v : got) std::fill(v.begin(), v.end(), kSentinel);
                    pool.run_split_multi_native(fm.f, jobs.data(), n, whole);
                    ++checked;
                    bool ok = true;
                    for (int e = 0; e < n && ok; ++e)
                        for (int t = 0; t < nts[(size_t) e]; ++t)
                            if (std::memcmp(want[(size_t) e * MAXT + (size_t) t].data(), got[(size_t) e * MAXT + (size_t) t].data(), H * sizeof(float)) != 0) {
                                std::printf("MISMATCH gu %d down %d: %d experts, active workers %d, whole %d, expert %d token %d\n",
                                            fm.gu, fm.d, n, k, (int) whole, e, t);
                                ok = false;
                                break;
                            }
                    if (!ok) ++bad;
                }
                pool.set_active_workers(W);
            }
            // the two halves, the pool quantizing the activations itself: until it has, the jobs' activation slots hold
            // another token's, so a gate/up part that read them early gives a differing row
            for (int n : ns) {
                std::vector<int> nts((size_t) n), idx((size_t) n);
                for (int e = 0; e < n; ++e) { nts[(size_t) e] = 1 + (int) (rng() % MAXT); idx[(size_t) e] = (int) (rng() % kBlobs); }
                std::vector<std::vector<float>> want((size_t) n * MAXT, std::vector<float>(H)), got((size_t) n * MAXT, std::vector<float>(H));
                for (int e = 0; e < n; ++e) {
                    float* o[MAXT];
                    for (int t = 0; t < nts[(size_t) e]; ++t) o[t] = want[(size_t) e * MAXT + (size_t) t].data();
                    serial_expert(fm, fm.blobs[(size_t) idx[(size_t) e]].data(), nts[(size_t) e], o);
                }
                for (const int mode : {0, 1, 2}) {
                    const bool quantize = mode == 0, whole = mode == 2;
                    std::vector<std::vector<uint8_t>> nact(MAXT);
                    std::vector<cpu::ActQ> actq(MAXT);
                    for (int t = 0; t < MAXT; ++t) {
                        nact[(size_t) t] = fm.nact[(size_t) (quantize ? (t + 1) % MAXT : t)];
                        actq[(size_t) t] = fm.actq[(size_t) (quantize ? (t + 1) % MAXT : t)];
                    }
                    cpu::BatchInputs in;
                    in.kind = cpu::q2_native_kernels(fm.f.gu_type) ? cpu::BatchInputs::kAny : cpu::BatchInputs::kNative;
                    in.n = H;
                    in.n_tok = MAXT;
                    for (int t = 0; t < MAXT; ++t) {
                        in.x[t] = fm.x[(size_t) t].data();
                        in.nact[t] = nact[(size_t) t].data();
                        in.act[t] = &actq[(size_t) t];
                    }
                    std::vector<cpu::ExpertJobMulti> jobs((size_t) n);
                    for (int e = 0; e < n; ++e) {
                        cpu::ExpertJobMulti& j = jobs[(size_t) e];
                        j.blob = fm.blobs[(size_t) idx[(size_t) e]].data();
                        j.nt = nts[(size_t) e];
                        for (int t = 0; t < j.nt; ++t) {
                            j.nact[t] = nact[(size_t) t].data();
                            j.act[t] = &actq[(size_t) t];
                            j.out[t] = got[(size_t) e * MAXT + (size_t) t].data();
                        }
                    }
                    for (auto& v : got) std::fill(v.begin(), v.end(), kSentinel);
                    pool.start_split_multi_native(fm.f, jobs.data(), n, quantize ? &in : nullptr, whole);
                    if (quantize && n % 2 == 1)   // the workers take the tokens; otherwise the host takes some itself
                        std::this_thread::sleep_for(std::chrono::microseconds(200));
                    pool.finish_split_multi_native();
                    ++checked;
                    bool ok = true;
                    for (int e = 0; e < n && ok; ++e)
                        for (int t = 0; t < nts[(size_t) e]; ++t)
                            if (std::memcmp(want[(size_t) e * MAXT + (size_t) t].data(), got[(size_t) e * MAXT + (size_t) t].data(), H * sizeof(float)) != 0) {
                                std::printf("MISMATCH in two halves%s%s, gu %d down %d: %d experts, expert %d token %d\n",
                                            quantize ? " quantizing the activations" : "", whole ? " whole" : "", fm.gu, fm.d, n, e, t);
                                ok = false;
                                break;
                            }
                    if (!ok) ++bad;
                }
            }
            // workers that went to sleep between batches wake into the next one
            {
                std::this_thread::sleep_for(cpu::ExpertPool::kSpinBeforeSleep + std::chrono::milliseconds(15));
                const int n = 3;
                std::vector<cpu::ExpertJobMulti> jobs((size_t) n);
                std::vector<std::vector<float>> want((size_t) n * MAXT, std::vector<float>(H)), got((size_t) n * MAXT, std::vector<float>(H));
                for (int e = 0; e < n; ++e) {
                    cpu::ExpertJobMulti& j = jobs[(size_t) e];
                    j.blob = fm.blobs[(size_t) e].data();
                    j.nt = 2;
                    float* o[MAXT];
                    for (int t = 0; t < 2; ++t) {
                        j.nact[t] = fm.nact[(size_t) t].data();
                        j.act[t] = &fm.actq[(size_t) t];
                        j.out[t] = got[(size_t) e * MAXT + (size_t) t].data();
                        o[t] = want[(size_t) e * MAXT + (size_t) t].data();
                    }
                    serial_expert(fm, j.blob, 2, o);
                }
                pool.run_split_multi_native(fm.f, jobs.data(), n);
                ++checked;
                for (int e = 0; e < n; ++e)
                    for (int t = 0; t < 2; ++t)
                        if (std::memcmp(want[(size_t) e * MAXT + (size_t) t].data(), got[(size_t) e * MAXT + (size_t) t].data(), H * sizeof(float)) != 0) {
                            std::printf("MISMATCH after sleep, gu %d down %d expert %d token %d\n", fm.gu, fm.d, e, t);
                            ++bad;
                            e = n;
                            break;
                        }
            }
        }
    }
    std::printf("pool_native_test: %d runs over %zu formats, %d mismatches\n", checked, formats.size(), bad);

    if (bench) {   // a decode layer (15 experts x 2 tokens) and a prompt-sized one (96 x 8), experts far apart in memory
        cpu::ExpertPool pool(W);
        for (const Format& fm : formats) {
            for (auto shape : {std::pair<int, int>{15, 2}, {96, 8}}) {
                const int n = shape.first, nt = shape.second, reps = n > 32 ? 40 : 200;
                std::vector<std::vector<float>> got((size_t) n * (size_t) nt, std::vector<float>(H));
                std::vector<cpu::ExpertJobMulti> jobs((size_t) n);
                std::vector<double> us;
                for (int r = 0; r < reps; ++r) {
                    for (int e = 0; e < n; ++e) {
                        cpu::ExpertJobMulti& j = jobs[(size_t) e];
                        j.blob = fm.blobs[(size_t) ((r * n + e) % kBlobs)].data();
                        j.nt = nt;
                        for (int t = 0; t < nt; ++t) {
                            j.nact[t] = fm.nact[(size_t) t].data();
                            j.act[t] = &fm.actq[(size_t) t];
                            j.out[t] = got[(size_t) e * (size_t) nt + (size_t) t].data();
                        }
                    }
                    const double t0 = now_ms();
                    pool.run_split_multi_native(fm.f, jobs.data(), n);
                    us.push_back((now_ms() - t0) * 1e3);
                }
                std::sort(us.begin(), us.end());
                const double med = us[us.size() / 2];
                std::printf("  gu %2d down %2d: %2d experts x %d tokens, %d workers + host: median %.1f us (%.1f GB/s)\n", fm.gu, fm.d, n, nt,
                            pool.workers(), med, (double) n * (double) fm.f.bytes / (med * 1e3));
            }
        }
    }
    return bad == 0 ? 0 : 1;
}
