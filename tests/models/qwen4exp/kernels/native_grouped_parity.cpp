// tests/models/qwen4exp/kernels/native_grouped_parity.cpp - native_expert_grouped's group stride (grid_groups) and its fused SwiGLU +
// q8_1 pass, against the launches before them (native_grouped_set_v1: a block row per possible group, SwiGLU and the
// q8_1 quantization as two kernels over all cap_entries).  Synthetic blobs, no model.
//
//     build/native_grouped_parity           the checks (a ctest; needs the GPU)
//     build/native_grouped_parity --bench   the checks, then v1/new timings of 48 calls in a graph (a window's layers)
//     build/native_grouped_parity --iq4-gs [--bench]   IQ4_XS gate/up through packed SwiGLU for both model widths
//     build/native_grouped_parity --glue-iq3 [--bench] Flash-Next IQ3_XXS routing and gate/up, T 1..8
//     build/native_grouped_parity --glue-iq4 [--bench] Flash-Next IQ4_XS routing through packed SwiGLU, T 1..8
//     build/native_grouped_parity --glue-down [--bench] Flash-Next down, T 1..8, time Q5_0 and IQ4_NL T 1/2/3/4/8
//     build/native_grouped_parity --glue    dec_moe_glue vs native_expert_grouped, every covered format pair, T 1..8
//                                           (--glue-t/--bench-gu/-down/-ff pick one configuration and time it)
//     --gu2 also checks the gate/up pair kernel; --bench-gu/-down/-ff/-h/-t/-gy/-phase/-sizes/-ab shape the timings
//
// The new launches take the fused gate/up + SwiGLU + q8_1 kernel where it applies (2048-value rows here), v1 never.
//
// Every gate/up format with every down format; calls of 0..cap groups of 1..T entries each (an empty call is what the
// verify window's PCIe call usually is), entries from 0 and from past 0 (the PCIe call's follow the VRAM call's),
// scattered destinations, stale scratch, grid_groups 0 (= cap), 1, 2, 3, 4 and above cap: the output must be BITWISE
// equal to v1's, the rows the call must not write included (both start from the same NaN pattern).
//
// Random bytes are valid codes for every format here (every grid index is in range); only the fp16 block scales are
// set, small enough that the SwiGLU outputs keep a finite fp16 q8_1 scale.
#include "../../../exclusive_cuda.hpp"
#include "qwada/artifact/dequant.hpp"
#include "qwada/core/diag.hpp"
#include "qwada/core/graph.hpp"
#include "qwada/models/qwen4exp/kernels/dec_moe.hpp"
#include "qwada/kernels/iq_kernels.hpp"
#include "qwada/models/qwen4exp/kernels/verify_kernels.hpp"
#define GGML_COMMON_IMPL_CPP
#include "qwada/ggml/ggml_common.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace k = qwada::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

template<typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}

const char* name_of(int t) {
    switch (t) {
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 19: return "IQ1_S";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 29: return "IQ1_M";
        case 42: return "Q2_0";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 7: return "Q5_1";
        case 6: return "Q5_0";
        case 8: return "Q8_0";
        case 40: return "NVFP4";
        default: return "?";
    }
}
int block_values(int t) { return t == 20 || t == 7 || t == 6 || t == 8 ? 32 : t == 42 || t == 40 ? 64 : 256; }
// NVFP4 experts end in {s_gate, s_up, s_down, 0}: FP32 scales in 0.5 .. 2
void append_nvfp4_tail(std::vector<uint8_t>& b, std::mt19937& rng) {
    std::uniform_real_distribution<float> u(0.5f, 2.0f);
    const float t[4] = {u(rng), u(rng), u(rng), 0.0f};
    const uint8_t* p = (const uint8_t*) t;
    b.insert(b.end(), p, p + sizeof t);
}


// `rows` rows of `n` values of format t: random bytes, then a finite fp16 scale in every block
std::vector<uint8_t> random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = k::iq_row_bytes(t, n), bs = k::iq_row_bytes(t, block_values(t));
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(2, 8), man(0, 1023), sgn(0, 1);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        if (t == 40) {
            // NVFP4: four UE4M3 sub-block scales, exponent 1..4: 2^-7 .. 2^-4 as ggml decodes them
            for (int j = 0; j < 4; ++j) w[o + j] = (uint8_t) (((1 + byte(rng) % 4) << 3) | (byte(rng) & 7));
        } else if (t == 29) {
            // IQ1_M: the fp16 scale is the top nibbles of its four scale words (bytes 48..55), the sign and the
            // exponent's top bits in the last: 0x1 / 0x2 there (0x9 / 0xA negative) keeps it in 2^-11 .. 2^-3
            const uint8_t nib = (uint8_t) ((sgn(rng) ? 0x8 : 0x0) | (1 + (byte(rng) & 1)));
            w[o + 55] = (uint8_t) ((w[o + 55] & 0x0F) | (nib << 4));
        } else if (t == 10 || t == 11) {
            // Q2_K {d, dmin} at offset 80, Q3_K {d} at 108: the fp16 scales end the block, 2^-14 .. 2^-11
            const size_t at = t == 10 ? 80 : 108;
            for (int j = 0; j < (t == 10 ? 2 : 1); ++j) {
                const uint16_t h = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | ((1 + ex(rng) % 4) << 10) | man(rng));
                std::memcpy(&w[o + at + 2 * j], &h, 2);
            }
        } else if (t == 14) {
            // Q6_K: the fp16 scale ends the block (offset 208); the codes and the int8 sub-scales stay random
            const uint16_t h = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | ((1 + ex(rng) % 4) << 10) | man(rng));
            std::memcpy(&w[o + 208], &h, 2);
        } else {   // the other formats start their block with the fp16 scale: 2^-13 .. 2^-6
            // (Q4_K / Q5_K: 2^-14 .. 2^-11, their 6-bit sub-scales multiply it by up to 63)
            const int e = (t == 12 || t == 13) ? 1 + ex(rng) % 4 : ex(rng);
            const uint16_t h = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (e << 10) | man(rng));
            std::memcpy(&w[o], &h, 2);
            if (t == 12 || t == 13 || t == 7) {   // Q4_K / Q5_K: dmin, Q5_1: m - the second fp16, as small
                const int em = (t == 7) ? ex(rng) : 1 + ex(rng) % 4;
                const uint16_t m = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (em << 10) | man(rng));
                std::memcpy(&w[o + 2], &m, 2);
            }
        }
    }
    return w;
}

// one window's worth of expert calls on one format pair: blobs, T tokens' q8_1 activations, cap = T * K entries
struct Setup {
    k::NativeExpertLayout L;
    int T = 0, K = 0, cap = 0, n_blobs = 0;
    size_t slot = 0;
    uint8_t* blobs = nullptr;
    uint8_t* xq = nullptr;
    uint8_t* scr = nullptr;
    size_t scr_bytes = 0;
    float* out = nullptr;
    size_t out_floats = 0;
    unsigned long long* ptr = nullptr;
    int32_t *start = nullptr, *n = nullptr, *dst = nullptr, *tok = nullptr;

    // `up`: the up rows' format (-1: gu's)
    Setup(int gu, int dt, int64_t H, int64_t FF, int tokens, int k_per_token, int blobs_n, std::mt19937& rng,
          cudaStream_t s, int up = -1) {
        L = k::native_expert_layout(gu, dt, H, FF, 0.0f, up);
        T = tokens; K = k_per_token; cap = T * K; n_blobs = blobs_n;
        slot = (L.bytes + 255) & ~(size_t) 255;
        blobs = dalloc<uint8_t>(slot * (size_t) n_blobs);
        for (int b = 0; b < n_blobs; ++b) {
            // gate rows | up rows (format gu, or up, H values each) | down rows (format dt, FF values each)
            auto blob = random_rows(gu, up < 0 ? 2 * FF : FF, H, rng);
            if (up >= 0) {
                const auto u = random_rows(up, FF, H, rng);
                blob.insert(blob.end(), u.begin(), u.end());
            }
            const auto down = random_rows(dt, H, FF, rng);
            blob.insert(blob.end(), down.begin(), down.end());
            if (gu == 40) append_nvfp4_tail(blob, rng);
            if (blob.size() != L.bytes) { std::fprintf(stderr, "blob %zu != %zu bytes\n", blob.size(), L.bytes); std::exit(2); }
            ck(cudaMemcpy(blobs + slot * (size_t) b, blob.data(), blob.size(), cudaMemcpyHostToDevice), "blob");
        }
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) T * H);
        for (auto& v : x) v = nd(rng);
        float* dx = dalloc<float>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        xq = dalloc<uint8_t>((size_t) T * (H / 32) * 36);
        k::quantize_q8_1_rows(dx, T, H, xq, s);
        ck(cudaStreamSynchronize(s), "quantize");
        cudaFree(dx);
        scr_bytes = k::native_expert_scratch_bytes(cap, FF);
        scr = dalloc<uint8_t>(scr_bytes);
        out_floats = (size_t) cap * H;
        out = dalloc<float>(out_floats);
        ptr = dalloc<unsigned long long>(cap);
        start = dalloc<int32_t>(cap + 1);
        n = dalloc<int32_t>(1);
        dst = dalloc<int32_t>(cap);
        tok = dalloc<int32_t>(cap);
    }
    ~Setup() {
        cudaFree(blobs); cudaFree(xq); cudaFree(scr); cudaFree(out);
        cudaFree(ptr); cudaFree(start); cudaFree(n); cudaFree(dst); cudaFree(tok);
    }
    // a plan: `groups` groups of 1..T entries from entry `base` on (as many as fit in cap)
    int plan(int groups, int base, std::mt19937& rng) {
        std::uniform_int_distribution<int> size(1, T);
        std::vector<int> sizes;
        int used = base;
        for (int g = 0; g < groups; ++g) {
            const int m = std::min(size(rng), cap - used);
            if (m <= 0) break;
            sizes.push_back(m);
            used += m;
        }
        return plan_sizes(sizes, base, rng);
    }
    // groups of these sizes from entry `base` on, each its own blob (as long as there are enough: a window's groups
    // are different experts); scattered destinations, random tokens
    int plan_sizes(const std::vector<int>& sizes, int base, std::mt19937& rng) {
        std::uniform_int_distribution<int> tk(0, T - 1);
        std::vector<int> order(n_blobs);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        std::vector<unsigned long long> p;
        std::vector<int32_t> st(1, base), tk_v, ds(cap);
        for (const int m : sizes) {
            p.push_back((unsigned long long) (blobs + slot * (size_t) order[p.size() % order.size()]));
            st.push_back(st.back() + m);
        }
        if (st.back() > cap) { std::fprintf(stderr, "plan: %d entries > cap %d\n", st.back(), cap); std::exit(2); }
        const int ng = (int) p.size();
        std::iota(ds.begin(), ds.end(), 0);
        std::shuffle(ds.begin(), ds.end(), rng);                  // scattered rows of `out`
        for (int e = 0; e < cap; ++e) tk_v.push_back(tk(rng));
        if (ng) ck(cudaMemcpy(ptr, p.data(), p.size() * 8, cudaMemcpyHostToDevice), "ptr");
        ck(cudaMemcpy(start, st.data(), st.size() * 4, cudaMemcpyHostToDevice), "start");
        ck(cudaMemcpy(n, &ng, 4, cudaMemcpyHostToDevice), "n");
        ck(cudaMemcpy(dst, ds.data(), ds.size() * 4, cudaMemcpyHostToDevice), "dst");
        ck(cudaMemcpy(tok, tk_v.data(), tk_v.size() * 4, cudaMemcpyHostToDevice), "tok");
        return ng;
    }
    // groups of at most T entries, as the engine passes them (one entry each at T 1)
    void call(int64_t grid_groups, cudaStream_t s) {
        k::native_expert_grouped(L, ptr, start, n, dst, tok, cap, cap, xq, scr, out, s, grid_groups, T);
    }
    // `out` after one call from the NaN pattern, the scratch holding `junk` (what earlier calls left there)
    std::vector<uint32_t> result(bool v1, int64_t grid_groups, int junk, cudaStream_t s) {
        ck(cudaMemset(out, 0xFF, out_floats * 4), "memset");
        ck(cudaMemset(scr, junk, scr_bytes), "memset");
        k::native_grouped_set_v1(v1);
        call(grid_groups, s);
        k::native_grouped_set_v1(false);
        ck(cudaStreamSynchronize(s), "sync");
        std::vector<uint32_t> o(out_floats);
        ck(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost), "out");
        return o;
    }
};

// the largest |got - ref| / |ref| over the floats both have finite (ref != 0), to tell rounding from a wrong result
double max_rel(const std::vector<uint32_t>& ref, const std::vector<uint32_t>& got) {
    double m = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        float a, b;
        std::memcpy(&a, &ref[i], 4);
        std::memcpy(&b, &got[i], 4);
        if (!std::isfinite(a) || !std::isfinite(b) || a == 0.0f) continue;
        m = std::max(m, std::fabs((double) b - (double) a) / std::fabs((double) a));
    }
    return m;
}

void check(int gu, int dt, int64_t H, int64_t FF, cudaStream_t s, std::mt19937& rng, int tokens = 6, int k_per_token = 4) {
    Setup S(gu, dt, H, FF, tokens, k_per_token, 9, rng, s);   // T tokens x K experts: cap KT entries, groups of 1..T
    int calls = 0, bad = 0;
    size_t written = 0;
    for (const int base : {0, 7}) {
        for (const int groups : {0, 1, 2, 3, 5, 8, 24}) {
            const int ng = S.plan(groups, base, rng);
            const auto ref = S.result(true, 0, 0x00, s);
            size_t w = 0;
            for (const uint32_t v : ref) w += v != 0xFFFFFFFFu;
            written += w;
            for (const int64_t gy : {(int64_t) 0, (int64_t) 1, (int64_t) 2, (int64_t) 3, (int64_t) 4, (int64_t) S.cap + 3}) {
                const auto got = S.result(false, gy, (calls & 1) ? 0x7F : 0x00, s);
                ++calls;
                size_t diff = 0;
                for (size_t i = 0; i < ref.size(); ++i) diff += ref[i] != got[i];
                if (diff) {
                    std::printf("  %-8s/%-7s base %d, %d groups, grid_groups %lld: %zu of %zu floats differ (max rel "
                                "%.3g)  FAIL\n", name_of(gu), name_of(dt), base, ng, (long long) gy, diff, ref.size(),
                                max_rel(ref, got));
                    ++bad;
                }
            }
        }
    }
    std::printf("%-8s/%-7s %5lld x %4lld  T %2d  %d calls: %s (%zu output floats written in all)\n", name_of(gu),
                name_of(dt), (long long) H, (long long) FF, S.T, calls, bad ? "FAIL" : "bitwise equal to v1", written);
    if (written == 0) { std::printf("  nothing was written: the check checked nothing  FAIL\n"); ++bad; }
    g_fail += bad;
}

// Keep the same expert and move token zero through each position, including across the down kernel's entry tiles.
void check_positions(cudaStream_t s, std::mt19937& rng) {
    constexpr int H = 2048, tokens = 8;
    Setup S(23, 12, H, 512, tokens, 1, 1, rng, s);
    std::vector<uint32_t> first;
    int bad = 0;
    for (int width = 1; width <= tokens; ++width) {
        S.T = width;
        S.plan_sizes({width}, 0, rng);
        std::vector<int32_t> idx(width);
        std::iota(idx.begin(), idx.end(), 0);
        for (int pos = 0; pos < width; ++pos) {
            ck(cudaMemcpy(S.tok, idx.data(), width * sizeof(int32_t), cudaMemcpyHostToDevice), "tok");
            ck(cudaMemcpy(S.dst, idx.data(), width * sizeof(int32_t), cudaMemcpyHostToDevice), "dst");
            const auto got = S.result(false, 0, 0, s);
            if (width == 1) first.assign(got.begin(), got.begin() + H);
            bad += !std::equal(first.begin(), first.end(), got.begin());
            std::rotate(idx.begin(), idx.end() - 1, idx.end());
        }
    }
    std::printf("IQ4_XS/Q4_K width and position: %d mismatches\n", bad);
    g_fail += bad;
}

// The packed result of the fused kernel is the down projection's input. Compare it before any down reduction.
std::vector<uint8_t> packed_gs(Setup& S, cudaStream_t s, bool unfused, int gy, int base, int count) {
    ck(cudaMemset(S.scr, unfused ? 0 : 0xff, S.scr_bytes), "stale scratch");
    k::native_grouped_set_v1(unfused);
    S.call(gy, s);
    k::native_grouped_set_v1(false);
    ck(cudaStreamSynchronize(s), "gate/up");
    const size_t plane = (S.cap * S.L.n_ff * sizeof(float) + 255) & ~size_t(255);
    const size_t stride = S.L.n_ff / 32 * 36;
    std::vector<uint8_t> packed(count * stride);
    ck(cudaMemcpy(packed.data(), S.scr + 3 * plane + base * stride, packed.size(), cudaMemcpyDeviceToHost), "SwiGLU");
    return packed;
}

double unpack_q8_1(const uint8_t* q, int i) {
    const uint8_t* b = q + (i / 32) * 36;
    return double(qwada::fp16_to_fp32(qwada::read_u16(b))) * int8_t(b[4 + (i % 32)]);
}

void check_q4_down(cudaStream_t s, uint64_t expected) {
    constexpr int H = 2048, FF = 512, T = 9, stride = FF / 32 * 36;
    std::mt19937 rng(316);
    Setup S(23, 12, H, FF, T, 1, 1, rng, s);
    S.plan_sizes({T}, 0, rng);
    // Draw fixed bits for both Q4_K scales and the inputs independently of host distributions.
    rng.seed(913);
    std::vector<uint8_t> w(H * S.L.d_row);
    for (auto& b : w) b = uint8_t(rng());
    for (size_t off = 0; off < w.size(); off += 144)
        for (int j : {1, 3}) w[off + j] = uint8_t((w[off + j] & 0x83u) | ((1 + rng() % 4) << 2));
    ck(cudaMemcpy(S.blobs + S.L.down_off, w.data(), w.size(), cudaMemcpyHostToDevice), "down weights");
    std::vector<float> x(T * FF);
    for (auto& v : x) v = (int(rng() & 0xffffu) - 32768) / 32768.f;
    ck(cudaMemcpy(S.out, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "down input");
    auto* hq = S.scr + 3 * T * FF * sizeof(float);
    k::quantize_q8_1_rows(S.out, T, FF, hq, s);
    ck(cudaStreamSynchronize(s), "pack down input");
    std::vector<uint8_t> packed(T * stride);
    ck(cudaMemcpy(packed.data(), hq, packed.size(), cudaMemcpyDeviceToHost), "down blocks");
    auto run = [&](bool v1) {
        ck(cudaMemset(S.out, 0xff, S.out_floats * 4), "stale down");
        k::native_grouped_set_v1(v1);
        S.call(0, s);
        ck(cudaStreamSynchronize(s), "down");
        std::vector<float> rows(S.out_floats);
        ck(cudaMemcpy(rows.data(), S.out, rows.size() * 4, cudaMemcpyDeviceToHost), "down rows");
        return rows;
    };
    k::native_expert_set_mode(-1, 2);
    std::vector<float> first;
    bool exact = true;
    for (int width = T; width > 0; --width) {
        S.T = width;
        ck(cudaMemcpy(S.start + 1, &width, sizeof(width), cudaMemcpyHostToDevice), "group width");
        std::vector<int32_t> dst(width);
        std::iota(dst.begin(), dst.end(), 0);
        for (int shift = 0; shift < width; ++shift) {
            ck(cudaMemcpy(S.dst, dst.data(), width * 4, cudaMemcpyHostToDevice), "rotated destinations");
            ck(cudaMemcpy(hq, packed.data(), width * stride, cudaMemcpyHostToDevice), "rotated inputs");
            const auto ref = run(true), got = run(false);
            if (first.empty()) first = got;
            exact &= !std::memcmp(got.data(), ref.data(), S.out_floats * 4);
            exact &= !std::memcmp(got.data(), first.data(), width * H * 4);
            std::rotate(dst.begin(), dst.begin() + 1, dst.end());
            std::rotate(packed.begin(), packed.begin() + stride, packed.begin() + width * stride);
        }
    }
    // Force the generic fallback with an incomplete output tile.
    S.T = T;
    S.L.n_embd = H - 1;
    int32_t dst[T];
    std::iota(dst, dst + T, 0);
    ck(cudaMemcpy(S.start + 1, &T, sizeof(T), cudaMemcpyHostToDevice), "partial group width");
    ck(cudaMemcpy(S.dst, dst, sizeof(dst), cudaMemcpyHostToDevice), "partial destinations");
    ck(cudaMemcpy(hq, packed.data(), packed.size(), cudaMemcpyHostToDevice), "partial down input");
    const auto got = run(false);
    for (int t = 0; t < T; ++t) {
        exact &= !std::memcmp(got.data() + t * (H - 1), first.data() + t * H, (H - 1) * sizeof(float));
        uint32_t tail;
        std::memcpy(&tail, got.data() + T * (H - 1) + t, sizeof(tail));
        exact &= tail == 0xffffffffu;
    }
    k::native_expert_set_mode(-1, 0);
    uint64_t hash = 14695981039346656037ull;
    for (size_t i = 0; i < first.size() * 4; ++i) hash = (hash ^ ((const uint8_t*) first.data())[i]) * 1099511628211ull;
    double maxabs = 0, maxref = 0;
    for (int r = 0; r < H; ++r) {
        float row[FF];
        for (int j = 0; j < FF; j += 256) qwada::dequantize_q4_K(w.data() + r * S.L.d_row + j / 256 * 144, row + j);
        for (int t = 0; t < T; ++t) {
            double dot = 0;
            for (int j = 0; j < FF; ++j) dot += row[j] * unpack_q8_1(packed.data(), t * FF + j);
            exact &= std::isfinite(first[t * H + r]);
            maxabs = std::max(maxabs, std::fabs(first[t * H + r] - dot));
            maxref = std::max(maxref, std::fabs(dot));
        }
    }
    const bool ok = exact && hash == expected && maxref > 0 && maxabs < 1e-5 * maxref;
    std::printf("Q4_K down: v1, widths and positions %s, hash %016llx, CPU max abs %.6e, max abs / max ref %.6e  %s\n",
                exact ? "bitwise" : "DIFF", (unsigned long long) hash, maxabs, maxabs / maxref, ok ? "PASS" : "FAIL");
    g_fail += !ok;
}

std::vector<double> iq4_dots(const k::NativeExpertLayout& L, const std::vector<uint8_t>& w,
                             const std::vector<uint8_t>& xq, int T) {
    const int H = (int) L.n_embd, FF = (int) L.n_ff;
    std::vector<float> weights(H);
    std::vector<double> dots(T * 2 * FF);
    for (int r = 0; r < 2 * FF; ++r) {
        for (int j = 0; j < H; j += 256)
            qwada::dequantize_iq4_xs(w.data() + r * L.gu_row + j / 256 * 136, weights.data() + j);
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < H; ++j)
                dots[(t * 2 * FF) + r] += weights[j] * unpack_q8_1(xq.data(), t * H + j);
    }
    return dots;
}

bool check_packed_swiglu(const std::vector<double>& dots, const std::vector<uint8_t>& got, int T, int FF,
                         double& maxerr, double& maxref) {
    bool valid = true;
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < FF; j += 32) {
            double h[32], peak = 0;
            for (int i = 0; i < 32; ++i) {
                const int r = t * 2 * FF + j + i;
                h[i] = dots[r] / (1 + std::exp(-dots[r])) * dots[r + FF];
                peak = std::max(peak, std::fabs(h[i]));
            }
            const double d = peak / 127.0, scale = __half2float(__float2half(float(d)));
            for (int i = 0; i < 32; ++i) {
                const double value = d ? scale * std::round(h[i] / d) : 0;
                const double diff = std::fabs(unpack_q8_1(got.data(), t * FF + j + i) - value);
                valid &= diff <= 1.1 * scale + 1e-5;   // rounding near a code boundary
                maxerr = std::max(maxerr, diff);
                maxref = std::max(maxref, std::fabs(value));
            }
        }
    return valid;
}

void check_iq4_gs(cudaStream_t s, int H, int FF, int down, uint64_t expected) {
    constexpr int T = k::kVerifyMaxT;
    std::mt19937 rng(316);
    Setup S(23, down, H, FF, T, 1, 1, rng, s);
    S.plan_sizes({T}, 0, rng);
    // Draw fixed bits independently of host distribution implementations.
    rng.seed(456);
    std::vector<uint8_t> w(S.L.down_off);
    for (auto& b : w) b = uint8_t(rng());
    for (size_t off = 0; off < w.size(); off += 136)
        w[off + 1] = uint8_t((w[off + 1] & 0x83u) | ((1 + rng() % 3) << 2));
    ck(cudaMemcpy(S.blobs, w.data(), w.size(), cudaMemcpyHostToDevice), "gate/up");
    std::vector<float> input(T * H);
    for (auto& x : input) x = (int(rng() & 0xffffu) - 32768) / 32768.f;
    ck(cudaMemcpy(S.out, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice), "input");
    k::quantize_q8_1_rows(S.out, T, H, S.xq, s);
    ck(cudaStreamSynchronize(s), "quantize");
    std::vector<uint8_t> xq(T * H / 32 * 36);
    ck(cudaMemcpy(xq.data(), S.xq, xq.size(), cudaMemcpyDeviceToHost), "input blocks");

    const size_t stride = FF / 32 * 36;
    auto run = [&](bool unfused, int width, int offset) {
        std::vector<int32_t> order(width);
        for (int i = 0; i < width; ++i) order[i] = (i + offset) % width;
        ck(cudaMemcpy(S.start + 1, &width, sizeof(width), cudaMemcpyHostToDevice), "width");
        ck(cudaMemcpy(S.tok, order.data(), width * sizeof(int32_t), cudaMemcpyHostToDevice), "tokens");
        S.T = width;
        return packed_gs(S, s, unfused, 0, 0, width);
    };
    k::native_expert_set_mode(-1, 1);
    const auto ref = run(true, T, 0), got = run(false, T, 0);
    bool exact = ref == got;
    // A word-aligned input offset forces the generic fused path on the same quantized bytes.
    uint8_t* aligned = S.xq;
    uint8_t* copy = dalloc<uint8_t>(xq.size() + 4);
    S.xq = copy + 4;
    ck(cudaMemcpy(S.xq, aligned, xq.size(), cudaMemcpyDeviceToDevice), "offset input");
    exact &= run(false, T, 0) == got;
    S.xq = aligned;
    cudaFree(copy);
    for (int width = 1; width <= T; ++width)
        for (int shift = 0; shift < width; ++shift) {
            const auto row = run(false, width, shift);
            for (int i = 0; i < width; ++i)
                exact &= !std::memcmp(row.data() + i * stride, ref.data() + (i + shift) % width * stride, stride);
        }
    // Stride through several experts, including an entry tile with a short tail and a nonzero start.
    Setup mixed(23, down, H, FF, 9, 3, 5, rng, s);
    const std::vector<int> sizes = {9, 1, 3, 2, 5};
    const int base = 3, count = std::accumulate(sizes.begin(), sizes.end(), 0);
    mixed.plan_sizes(sizes, base, rng);
    const auto multi = packed_gs(mixed, s, true, 0, base, count);
    for (int gy : {0, 1, 2, 4}) exact &= packed_gs(mixed, s, false, gy, base, count) == multi;
    k::native_expert_set_mode(-1, 0);
    uint64_t hash = 14695981039346656037ull;
    for (auto b : got) hash = (hash ^ b) * 1099511628211ull;

    const auto dots = iq4_dots(S.L, w, xq, T);
    double maxerr = 0, maxref = 0;
    const bool valid = check_packed_swiglu(dots, got, T, FF, maxerr, maxref);
    bool ok = exact && valid && maxref > 0 && hash == expected;
    std::printf("IQ4_XS %d x %d packed SwiGLU: v1, offset, groups and positions %s, hash %016llx, CPU max abs %.6e, "
                "max abs / max ref %.6e  %s\n", H, FF, exact ? "bitwise" : "DIFF", (unsigned long long) hash,
                maxerr, maxerr / maxref, ok ? "PASS" : "FAIL");
    g_fail += !ok;
}

// ------------------------------------------------------------------------------------------------ --bench
// A window's 48 calls, one per layer, each with ITS OWN experts as the layers have: copies of the Setup's blobs in one
// arena, so the weights stream from DRAM as in the engine.  (48 calls re-reading the same few experts would read part of them
// from L2; the engine's layers share none.)
struct Layers {
    uint8_t* arena = nullptr;
    std::vector<unsigned long long*> ptr;           // per layer: its groups' blobs (device)
    Layers(Setup& S, int ng, int table_size = 0) {
        const int per = std::max(ng, 1);
        arena = dalloc<uint8_t>(S.slot * (size_t) (48 * per));
        for (int l = 0; l < 48; ++l) {
            std::vector<unsigned long long> p;
            for (int j = 0; j < per; ++j) {
                uint8_t* d = arena + S.slot * (size_t) (l * per + j);
                ck(cudaMemcpy(d, S.blobs + S.slot * (size_t) ((l * per + j) % S.n_blobs), S.L.bytes,
                              cudaMemcpyDeviceToDevice), "blob copy");
                p.push_back((unsigned long long) d);
            }
            if (table_size > per) p.resize(table_size);
            unsigned long long* dp = dalloc<unsigned long long>(p.size());
            ck(cudaMemcpy(dp, p.data(), p.size() * 8, cudaMemcpyHostToDevice), "ptr");
            ptr.push_back(dp);
        }
    }
    Layers(const Layers&) = delete;
    Layers& operator=(const Layers&) = delete;
    ~Layers() {
        for (auto* p : ptr) cudaFree(p);
        cudaFree(arena);
    }
};

// the 48 calls of one variant captured in one graph
cudaGraphExec_t make_graph(cudaStream_t s, Setup& S, const Layers& Ls, bool v1, int64_t gy, int64_t group_entries, int gu2 = -1,
                           int gs = -1) {
    k::native_grouped_set_v1(v1);
    if (gu2 >= 0) k::native_grouped_set_gu2(gu2);
    if (gs >= 0) k::native_grouped_set_gu_swiglu(gs != 0);
    cudaGraph_t g;
    cudaGraphExec_t ge;
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture");
    for (int l = 0; l < 48; ++l)
        k::native_expert_grouped(S.L, Ls.ptr[l], S.start, S.n, S.dst, S.tok, S.cap, S.cap, S.xq, S.scr, S.out, s, gy, group_entries);
    ck(cudaStreamEndCapture(s, &g), "capture");
    qwada::core::prefer_shared_carveout(g);
    ck(cudaGraphInstantiate(&ge, g, 0), "instantiate");
    ck(cudaGraphDestroy(g), "graph");
    k::native_grouped_set_v1(false);
    k::native_grouped_set_gu_swiglu(true);
    return ge;
}

// one launch of the graph: microseconds per call
float launch_us(cudaStream_t s, cudaGraphExec_t ge, cudaEvent_t e0, cudaEvent_t e1) {
    ck(cudaEventRecord(e0, s), "record");
    ck(cudaGraphLaunch(ge, s), "launch");
    ck(cudaEventRecord(e1, s), "record");
    ck(cudaEventSynchronize(e1), "bench");
    float ms = 0;
    ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
    return 1e3f * ms / 48.0f;
}

float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// The two variants' launches ALTERNATE (v1-new, new-v1, ...) after a warm-up, and each reports its median: a card
// under sustained load steps its clock down after a fraction of a second (a gate/up call can slow by over 10%
// within one run), and whichever variant ran before the step would look faster.
constexpr int kWarmPairs = 20, kPairs = 40;

void bench_iq4_gs(cudaStream_t s, int H, int FF, int down, int K) {
    std::mt19937 rng(316);
    k::native_expert_set_mode(-1, 1);
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    for (int t = 1; t <= k::kVerifyMaxT; ++t) {
        // Half the experts recur across all tokens. Each remaining route has a distinct expert.
        Setup S(23, down, H, FF, t, K, 2, rng, s);
        std::vector<int> groups(K / 2, t);
        groups.insert(groups.end(), t * K / 2, 1);
        const int ng = S.plan_sizes(groups, 0, rng);
        std::vector<int32_t> tok(t * K);
        for (int i = 0; i < t * K; ++i) tok[i] = i % t;
        ck(cudaMemcpy(S.tok, tok.data(), tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "tokens");
        const Layers layers(S, ng);
        const auto graph = make_graph(s, S, layers, false, 0, t);
        std::vector<float> us;
        for (int i = 0; i < kWarmPairs + kPairs; ++i) {
            const float elapsed = launch_us(s, graph, e0, e1);
            if (i >= kWarmPairs) us.push_back(elapsed);
        }
        const float md = median(us);
        std::printf("IQ4_XS %d x %d T %d, %d experts: %.3f us, %.1f GB/s of weights\n",
                    H, FF, t, ng, md, ng * double(S.L.down_off) / md / 1e3);
        ck(cudaGraphExecDestroy(graph), "graph");
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    k::native_expert_set_mode(-1, 0);
}

// the shape and variants --bench measures; each has a command-line flag (--bench-gu N, ...)
struct BenchOptions {
    int gu = 21, down = 23, ff = 768, t = 4, gy = 0, phase = 0, h = 2560;
    std::string sizes;    // another window's group sizes, e.g. "6,6,5,3,1"
    std::string ab;       // "gu2" / "gs": A / B of the new launches without / with the gate/up pair kernel / the
                          // fused gate/up + SwiGLU kernel
};

void bench(cudaStream_t s, std::mt19937& rng, const BenchOptions& bo) {
    std::printf("\n--bench: microseconds per call, a window's 48 calls in a graph, each layer with its own experts (the\n"
                "weights stream from DRAM as in the engine); v1 / new (grid_groups): medians of %d launches each,\n"
                "alternating, after %d warm-up pairs - idle GPU assumed\n", kPairs, kWarmPairs);
    // a verify window's shape: 4 tokens x 10 experts, 2560 x 768 IQ3_S / IQ4_XS experts (--bench-gu / --bench-down /
    // --bench-ff for other formats: 18 / 20 / 640 is IQ3_XXS with IQ4_NL down projections)
    Setup S(bo.gu, bo.down, bo.h, bo.ff, bo.t, 10, 32, rng, s);
    std::vector<int> vram(16, 1);
    vram.insert(vram.end(), 12, 2);                                   // 28 groups, 40 entries
    if (!bo.sizes.empty()) {
        vram.clear();
        for (const char* q = bo.sizes.c_str(); *q;) { vram.push_back(std::atoi(q)); while (*q && *q != ',') ++q; if (*q) ++q; }
    }
    const struct { const char* what; std::vector<int> sizes; int64_t gy; } rows[] = {
        {"no group (the PCIe call at pcie_frac 0)", {}, 4},
        {"1 group of 2 entries (a PCIe call)", {2}, 4},
        {"VRAM groups", vram, bo.gy},
        {"8 groups of T entries", std::vector<int>(8, bo.t), bo.gy},
        {"8 groups of 1 entry (a one-token call)", std::vector<int>(8, 1), 0},
    };
    const bool ab_gu2 = bo.ab == "gu2", ab_gs = bo.ab == "gs";
    k::native_expert_set_mode(-1, bo.phase);   // 1: gate/up + SwiGLU only, 2: down only
    if (ab_gu2) std::printf("  A / B: the new launches without / with the gate/up pair kernel\n");
    if (ab_gs) std::printf("  A / B: the new launches without / with the fused gate/up + SwiGLU kernel\n");
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    for (const auto& r : rows) {
        const int ng = S.plan_sizes(r.sizes, 0, rng);
        if (bo.phase == 2) {
            k::native_expert_set_mode(-1, 1);
            S.call(r.gy, s);
            ck(cudaStreamSynchronize(s), "prepare down inputs");
            k::native_expert_set_mode(-1, 2);
        }
        const Layers Ls(S, ng);                                       // 48 layers of experts, as the engine has
        const int64_t ge = r.sizes.empty() ? 1 : *std::max_element(r.sizes.begin(), r.sizes.end());   // the largest group
        // --bench-ab gu2: the new launches without / with native_gu2_kernel instead of v1 / new
        cudaGraphExec_t ga = ab_gu2  ? make_graph(s, S, Ls, false, r.gy, ge, 0)
                             : ab_gs ? make_graph(s, S, Ls, false, r.gy, ge, -1, 0)
                                     : make_graph(s, S, Ls, true, 0, ge);
        cudaGraphExec_t gb = make_graph(s, S, Ls, false, r.gy, ge, ab_gu2 ? 1 : -1);
        std::vector<float> ta, tb;
        for (int i = 0; i < kWarmPairs + kPairs; ++i) {
            const bool a_first = i % 2 == 0;
            const float x = launch_us(s, a_first ? ga : gb, e0, e1), y = launch_us(s, a_first ? gb : ga, e0, e1);
            if (i < kWarmPairs) continue;
            ta.push_back(a_first ? x : y);
            tb.push_back(a_first ? y : x);
        }
        ck(cudaGraphExecDestroy(ga), "graph");
        ck(cudaGraphExecDestroy(gb), "graph");
        const size_t bytes = (bo.phase == 1 ? S.L.down_off : bo.phase == 2 ? S.L.bytes - S.L.down_off : S.L.bytes);
        std::printf("  %-34s %8.2f / %8.2f us (%d groups, grid_groups %lld, %.0f GB/s of weights)\n", r.what,
                    median(ta), median(tb), ng, (long long) r.gy, (double) ng * bytes / median(tb) / 1e3);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

// ------------------------------------------------------------------------------------------------ --glue
// Replay routing and gate/up with distinct weights per layer. IQ4_XS includes packed SwiGLU whether fused or separate.
void bench_glue_projections(cudaStream_t s, Setup& S, k::DmGlueArgs a, int groups, bool down = false) {
    Layers layers(S, groups, a.n_expert);
    // Down-only replays need each layer's own plan and packed input after disabling the producers.
    const int cap = a.n_tok * a.k;
    const size_t stride = k::native_expert_scratch_bytes(cap, S.L.n_ff);
    auto* plans = down ? dalloc<k::DmPlan>(layers.ptr.size()) : nullptr;
    auto* scratch = down ? dalloc<uint8_t>(layers.ptr.size() * stride) : nullptr;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture");
    for (size_t l = 0; l < layers.ptr.size(); ++l) {
        a.ptab = layers.ptr[l];
        if (down) a.plan = plans + l;
        k::dec_moe_glue(S.L, a, down ? scratch + l * stride : S.scr, S.out, cap, s);
    }
    // A single-stream capture ends with the down projection.
    const bool packed = S.L.gu_type == 23;
    cudaGraphNode_t target = nullptr;
    size_t count = 1, matches = 0;
    if (packed || down) {
        cudaStreamCaptureStatus status;
        const cudaGraphNode_t* tail = nullptr;
#if CUDART_VERSION >= 13000
        ck(cudaStreamGetCaptureInfo(s, &status, nullptr, nullptr, &tail, nullptr, &count), "down node");
#else
        ck(cudaStreamGetCaptureInfo_v2(s, &status, nullptr, nullptr, &tail, &count), "down node");
#endif
        if (count != 1 || !tail) { std::printf("unexpected capture tail\n"); std::exit(2); }
        target = tail[0];
    }
    ck(cudaStreamEndCapture(s, &graph), "capture");
    qwada::core::prefer_shared_carveout(graph);
    ck(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    if (down) {
        ck(cudaGraphLaunch(exec, s), "prepare down");
        ck(cudaStreamSynchronize(s), "prepare down");
        std::vector<k::DmPlan> saved(layers.ptr.size());
        ck(cudaMemcpy(saved.data(), plans, saved.size() * sizeof(*plans), cudaMemcpyDeviceToHost), "plans");
        for (size_t l = 0; l < saved.size(); ++l) {
            const auto& plan = saved[l];
            bool ok = plan.counts[0] == groups && plan.counts[1] == 7 * a.n_tok;
            for (int g = 0; g < groups; ++g) {
                ok &= plan.ptr[g] == (unsigned long long) (layers.arena + (l * groups + g) * S.slot);
                ok &= plan.start[g + 1] - plan.start[g] == (g < 3 ? a.n_tok : 1);
            }
            if (!ok) {
                std::printf("unexpected down plan at layer %zu\n", l);
                std::exit(2);
            }
        }
    } else if (!packed) ck(cudaGraphGetRootNodes(graph, &target, &count), "root");
    cudaKernelNodeParams selected;
    ck(cudaGraphKernelNodeGetParams(target, &selected), "selected kernel");
    ck(cudaGraphGetNodes(graph, nullptr, &count), "nodes");
    std::vector<cudaGraphNode_t> nodes(count);
    ck(cudaGraphGetNodes(graph, nodes.data(), &count), "nodes");
    for (auto node : nodes) {
        cudaKernelNodeParams params;
        ck(cudaGraphKernelNodeGetParams(node, &params), "kernel");
        const bool match = params.func == selected.func;
        if (match) ++matches;
        if (down ? !match : packed == match) ck(cudaGraphNodeSetEnabled(exec, node, 0), "disable");
    }
    if (matches != layers.ptr.size()) { std::printf("unexpected node count %zu\n", matches); std::exit(2); }
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    std::vector<float> times;
    for (int i = 0; i < kWarmPairs + kPairs; ++i) {
        const float us = launch_us(s, exec, e0, e1);
        if (i >= kWarmPairs) times.push_back(us);
    }
    const float us = median(times);
    if (down)
        std::printf("glue %s down T %d, %d experts: %.3f us, %.1f GB/s of weights\n", name_of(S.L.d_type),
                    a.n_tok, groups, us, groups * double(S.L.bytes - S.L.down_off) / us / 1e3);
    else
        std::printf("glue %s gate/up%s T %d, %d experts: %.3f us, %.1f GB/s of weights\n", name_of(S.L.gu_type),
                    packed ? "+SwiGLU" : "", a.n_tok, groups, us, groups * double(S.L.down_off) / us / 1e3);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    if (down) { cudaFree(scratch); cudaFree(plans); }
}

// Scalar dequantization for one row. Also bound the difference due to the integer dot's truncation per sub-block.
double iq3_dot(const uint8_t* w, const uint8_t* x, int h, double& rounded) {
    double sum = 0;
    rounded = 0;
    for (int k = 0; k < h / 32; ++k, x += 36) {
        const uint8_t* b = w + 98 * (k / 8);
        uint32_t aux;
        std::memcpy(&aux, b + 66 + 4 * (k % 8), sizeof(aux));
        const double d = double(qwada::fp16_to_fp32(qwada::read_u16(b))) * qwada::fp16_to_fp32(qwada::read_u16(x));
        double dot = 0;
        for (int j = 0; j < 32; ++j) {
            const int signs = ksigns_iq2xs[(aux >> (7 * (j / 8))) & 127];
            const uint32_t grid = iq3xxs_grid[b[2 + 8 * (k % 8) + j / 4]];
            const int v = (grid >> (8 * (j % 4))) & 255;
            const double weight = (signs & (1 << (j % 8)) ? -v : v) * (0.5 + (aux >> 28)) * 0.5;
            dot += weight * int8_t(x[4 + j]);
        }
        sum += d * dot;
        rounded += d * std::trunc(dot);
    }
    return sum;
}

void check_down_rows(const k::NativeExpertLayout& L, const std::vector<uint8_t>& weights, const std::vector<uint8_t>& hq,
                     const std::vector<float>& rows, bool exact) {
    const int H = (int) L.n_embd, FF = (int) L.n_ff, T = (int) rows.size() / H;
    const bool q5 = L.d_type == 6;
    const size_t block = k::iq_row_bytes(L.d_type, 32);
    uint64_t hash = 14695981039346656037ull;
    for (size_t i = 0; i < rows.size() * sizeof(float); ++i) hash = (hash ^ ((const uint8_t*) rows.data())[i]) * 1099511628211ull;
    double maxabs = 0, maxref = 0, maxcorr = 0, maxcorrected = 0;
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < H; ++r) {
            double dot = 0, correction = 0;
            for (int j = 0; j < FF; j += 32) {
                const auto* w = weights.data() + r * L.d_row + (j / 32) * block;
                const auto* x = hq.data() + (t * FF + j) / 32 * 36;
                float values[32];
                if (q5) qwada::dequantize_q5_0(w, values);
                else qwada::dequantize_iq4_nl(w, values);
                double sum = 0;
                for (int i = 0; i < 32; ++i) {
                    const double v = unpack_q8_1(x, i);
                    sum += v;
                    dot += values[i] * v;
                }
                // Q5_0 subtracts the offset using the stored sum from before activation quantization.
                if (q5) correction += 16.0 * qwada::fp16_to_fp32(qwada::read_u16(w)) *
                                      (sum - qwada::fp16_to_fp32(qwada::read_u16(x + 2)));
            }
            const double got = rows[t * H + r];
            exact &= std::isfinite(got);
            maxref = std::max(maxref, std::fabs(dot));
            maxabs = std::max(maxabs, std::fabs(got - dot));
            maxcorrected = std::max(maxcorrected, std::fabs(dot + correction));
            maxcorr = std::max(maxcorr, std::fabs(got - (dot + correction)));
        }
    const uint64_t expected = q5 ? 0x90052fa5931e4693ull : 0x72401a3a4675a0b1ull;
    const bool ok = exact && hash == expected && maxref > 0 && maxcorr < 1e-5 * maxcorrected;
    std::printf("glue %s down: v1, widths and positions %s, hash %016llx, CPU max abs %.6e, max abs / max ref %.6e",
                name_of(L.d_type), exact ? "bitwise" : "DIFF", (unsigned long long) hash, maxabs, maxabs / maxref);
    if (q5) std::printf(", stored sum max abs %.6e, max abs / max ref %.6e", maxcorr, maxcorr / maxcorrected);
    std::printf("  %s\n", ok ? "PASS" : "FAIL");
    g_fail += !ok;
}

void check_glue_projections(cudaStream_t s, int gu, bool bench, int down = 0) {
    constexpr int H = 2560, FF = 640, T = k::kVerifyMaxT, K = 10, N = 512, stride = H / 32 * 36;
    std::mt19937 rng(316);
    Setup S(gu, down ? down : 6, H, FF, T, K, 2, rng, s);
    if (!k::dec_moe_glue_ok(S.L)) { std::printf("%s glue unavailable  FAIL\n", name_of(gu)); ++g_fail; return; }
    const size_t block = k::iq_row_bytes(gu, 256);
    rng.seed(519);
    std::vector<uint8_t> weights(S.L.down_off);
    for (int b = S.n_blobs - 1; b >= 0; --b) {
        for (auto& v : weights) v = uint8_t(rng());
        for (size_t i = 1; i < weights.size(); i += block) weights[i] = uint8_t((weights[i] & 0x83u) | ((1 + rng() % 3) << 2));
        ck(cudaMemcpy(S.blobs + b * S.slot, weights.data(), weights.size(), cudaMemcpyHostToDevice), "weights");
    }
    std::vector<uint8_t> down_weights;
    std::vector<uint32_t> first_down;
    bool down_exact = true;
    if (down) {
        std::mt19937 down_rng(911);
        down_weights.resize(S.L.bytes - S.L.down_off);
        for (auto& v : down_weights) v = uint8_t(down_rng());
        const size_t bs = k::iq_row_bytes(down, 32);
        for (size_t i = 1; i < down_weights.size(); i += bs)
            down_weights[i] = uint8_t((down_weights[i] & 0x83u) | ((1 + down_rng() % 7) << 2));
        ck(cudaMemcpy(S.blobs + S.L.down_off, down_weights.data(), down_weights.size(), cudaMemcpyHostToDevice), "down");
    }
    std::vector<float> input(T * H);
    for (auto& v : input) v = (int(rng() & 0xffffu) - 32768) / 32768.f;
    ck(cudaMemcpy(S.out, input.data(), input.size() * 4, cudaMemcpyHostToDevice), "input");
    k::quantize_q8_1_rows(S.out, T, H, S.xq, s);
    ck(cudaStreamSynchronize(s), "quantize");
    std::vector<uint8_t> xq(T * stride);
    ck(cudaMemcpy(xq.data(), S.xq, xq.size(), cudaMemcpyDeviceToHost), "activations");

    // Each token has three recurring experts, four private experts and three CPU routes.
    std::vector<unsigned long long> table(N);
    for (int i = 0; i < 3 + 4 * T; ++i) table[i] = (unsigned long long) (S.blobs + (i % S.n_blobs) * S.slot);
    auto* ptab = dalloc<unsigned long long>(N);
    ck(cudaMemcpy(ptab, table.data(), N * 8, cudaMemcpyHostToDevice), "table");
    std::vector<int32_t> ids(T * K);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < K; ++j) ids[t * K + j] = j < 3 ? j : j < 7 ? j + 4 * t : N - K + j;
    ck(cudaMemcpy(S.dst, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    auto* plan = dalloc<k::DmPlan>(1);
    k::DmGlueArgs a;
    a.ids = S.dst; a.ptab = ptab; a.k = K; a.n_expert = N; a.plan = plan; a.xq = S.xq;
    bool exact = true;
    uint64_t hash = 14695981039346656037ull;
    std::vector<float> first(2 * T * FF);
    constexpr int hstride = FF / 32 * 36;
    std::vector<uint8_t> first_hq(T * hstride), edge_ref(S.n_blobs * hstride);
    auto read_hq = [&](int cap, int entries) {
        std::vector<uint8_t> hq(entries * hstride);
        if (!entries) return hq;
        ck(cudaMemcpy(hq.data(), S.scr + 3 * cap * FF * sizeof(float), hq.size(), cudaMemcpyDeviceToHost), "packed SwiGLU");
        return hq;
    };
    for (int width = T; width > 0; --width) {
        a.n_tok = width;
        const int cap = width * K, plane = cap * FF, active = width * 7 * FF;
        const bool raw = gu == 18 || width > 1;
        std::vector<float> got(2 * plane), ref(2 * plane);
        std::vector<uint32_t> out(down ? cap * H : 0);
        for (int shift = 0; shift < width; ++shift) {
            ck(cudaMemset(S.scr, 0xff, S.scr_bytes), "stale scratch");
            if (down) ck(cudaMemset(S.out, 0xff, out.size() * 4), "stale down");
            k::dec_moe_glue(S.L, a, S.scr, S.out, cap, s);
            ck(cudaStreamSynchronize(s), "glue");
            if (down) {
                ck(cudaMemcpy(out.data(), S.out, out.size() * 4, cudaMemcpyDeviceToHost), "down rows");
                if (width == T && !shift) first_down = out;
                // Private expert ids advance by four, so each route uses the same blob across positions.
                for (int i = 0; i < width; ++i) {
                    const auto* rows = out.data() + i * K * H;
                    const auto* expected = first_down.data() + (i + shift) % width * K * H;
                    down_exact &= !std::memcmp(rows, expected, 7 * H * 4);
                    for (int j = 7 * H; j < K * H; ++j) down_exact &= rows[j] == 0xffffffffu;
                }
            }
            if (raw) ck(cudaMemcpy(got.data(), S.scr, got.size() * 4, cudaMemcpyDeviceToHost), "gate/up");
            const auto hq = gu == 23 ? read_hq(cap, 7 * width) : std::vector<uint8_t>{};
            if (!shift) {
                int counts[2];
                ck(cudaMemcpy(counts, plan, sizeof counts, cudaMemcpyDeviceToHost), "counts");
                exact &= counts[0] == 3 + 4 * width && counts[1] == 7 * width;
                if (width == T || (gu == 23 && width == 1)) {
                    // Check the same inputs with only word alignment.
                    auto* copy = dalloc<uint8_t>(xq.size() + 4);
                    ck(cudaMemcpy(copy + 4, S.xq, xq.size(), cudaMemcpyDeviceToDevice), "offset activations");
                    a.xq = copy + 4;
                    ck(cudaMemset(S.scr, 0, S.scr_bytes), "clear gate/up");
                    k::dec_moe_glue(S.L, a, S.scr, S.out, cap, s);
                    ck(cudaStreamSynchronize(s), "direct loads");
                    if (gu == 23) exact &= hq == read_hq(cap, 7 * width);
                    if (raw) {
                        ck(cudaMemcpy(ref.data(), S.scr, ref.size() * 4, cudaMemcpyDeviceToHost), "direct gate/up");
                        for (int side = 0; side < 2; ++side)
                            exact &= !std::memcmp(got.data() + side * plane, ref.data() + side * plane, active * 4);
                    }
                    a.xq = S.xq;
                    cudaFree(copy);
                }
                ck(cudaMemset(S.scr, 0, S.scr_bytes), "reference scratch");
                if (down) ck(cudaMemset(S.out, 0xff, out.size() * 4), "reference down");
                k::native_grouped_set_v1(true);
                k::native_expert_grouped(S.L, plan->ptr, plan->start, plan->counts, plan->dst, plan->tok, cap, cap,
                                         S.xq, S.scr, S.out, s);
                k::native_grouped_set_v1(false);
                ck(cudaStreamSynchronize(s), "reference");
                if (down) {
                    std::vector<uint32_t> expected(out.size());
                    ck(cudaMemcpy(expected.data(), S.out, expected.size() * 4, cudaMemcpyDeviceToHost), "reference down rows");
                    down_exact &= out == expected;
                }
                if (raw) ck(cudaMemcpy(ref.data(), S.scr, ref.size() * 4, cudaMemcpyDeviceToHost), "reference gate/up");
                if (gu == 23) {
                    exact &= hq == read_hq(cap, 7 * width);
                    for (auto b : hq) hash = (hash ^ b) * 1099511628211ull;
                    if (width == T) std::copy_n(hq.data(), first_hq.size(), first_hq.data());
                    if (width == 1) edge_ref = read_hq(cap, S.n_blobs);
                }
            }
            if (gu == 23)
                for (int i = 0; i < width; ++i)
                    exact &= !std::memcmp(hq.data() + i * hstride, first_hq.data() + (i + shift) % width * hstride, hstride);
            for (int side = 0; raw && side < 2; ++side) {
                const float* data = got.data() + side * plane;
                if (!shift) {
                    exact &= !std::memcmp(data, ref.data() + side * plane, active * 4);
                    if (gu == 18)
                        for (int i = 0; i < active * 4; ++i) hash = (hash ^ ((const uint8_t*) data)[i]) * 1099511628211ull;
                    if (width == T) std::copy_n(data, T * FF, first.data() + side * T * FF);
                }
                for (int i = 0; i < width; ++i)
                    exact &= !std::memcmp(data + i * FF, first.data() + (side * T + (i + shift) % width) * FF, FF * 4);
            }
            std::rotate(xq.begin(), xq.begin() + stride, xq.begin() + width * stride);
            ck(cudaMemcpy(S.xq, xq.data(), xq.size(), cudaMemcpyHostToDevice), "rotate");
        }
        if (bench && !down && gu == 23 && width == 1) {
            // A packed tile needs a full activation block. Check the cost when few experts are resident.
            std::iota(ids.begin(), ids.begin() + K, 0);
            ck(cudaMemcpy(S.dst, ids.data(), K * sizeof(int32_t), cudaMemcpyHostToDevice), "single-token routes");
            for (int groups = 1; groups <= K; ++groups) bench_glue_projections(s, S, a, groups);
        } else if (bench && !down) {
            bench_glue_projections(s, S, a, 3 + 4 * width);
        } else if (bench && down && (width == 2 || width == 3 || width == 4 || width == T)) {
            bench_glue_projections(s, S, a, 3 + 4 * width, true);
        }
    }
    // The one-token v1 call left a reference row for each blob at the start of out.
    std::vector<uint32_t> rows(S.n_blobs * H);
    ck(cudaMemcpy(rows.data(), S.out, rows.size() * 4, cudaMemcpyDeviceToHost), "reference rows");
    if (down) {
        // Hash the single-token path itself, using every input from the widest window.
        std::vector<float> single(T * H);
        for (int t = 0; t < T; ++t) {
            a.xq = S.xq + t * stride;
            ck(cudaMemsetAsync(S.out, 0xff, H * sizeof(float), s), "stale first row");
            k::dec_moe_glue(S.L, a, S.scr, S.out, K, s);
            ck(cudaMemcpyAsync(single.data() + t * H, S.out, H * sizeof(float), cudaMemcpyDeviceToHost, s), "single row");
        }
        ck(cudaStreamSynchronize(s), "single rows");
        a.xq = S.xq;
        for (int t = 0; t < T; ++t)
            down_exact &= !std::memcmp(single.data() + t * H, first_down.data() + t * K * H, H * 4);
        if (bench) bench_glue_projections(s, S, a, 7, true);
        // Scatter group sizes T..1 across the window, then leave every route on the CPU.
        // Even expert ids use the same weights as the single-token rows checked against the CPU.
        a.n_tok = T;
        for (int groups : {T, 0}) {
            std::vector<int32_t> routes(T * K, N - 1);
            for (int g = 0; g < groups; ++g)
                for (int t = g; t < T; ++t) routes[t * K + (t + g) % K] = 2 * g;
            if (groups) routes[1] = routes[0];   // duplicate resident ID within the first token
            ck(cudaMemcpyAsync(S.dst, routes.data(), routes.size() * 4, cudaMemcpyHostToDevice, s), "sparse ids");
            ck(cudaMemsetAsync(plan, 0xff, sizeof(*plan), s), "stale plan");
            ck(cudaMemsetAsync(S.out, 0xff, S.out_floats * 4, s), "stale rows");
            k::dec_moe_glue(S.L, a, S.scr, S.out, T * K, s);
            std::vector<uint32_t> out(S.out_floats);
            ck(cudaMemcpyAsync(out.data(), S.out, out.size() * 4, cudaMemcpyDeviceToHost, s), "sparse rows");
            ck(cudaStreamSynchronize(s), "sparse down");
            for (int i = 0; i < T * K; ++i) {
                const auto* row = out.data() + i * H;
                if (i != 1 && routes[i] != N - 1) down_exact &= !std::memcmp(row, single.data() + i / K * H, H * 4);
                else for (int j = 0; j < H; ++j) down_exact &= row[j] == 0xffffffffu;
            }
        }
        a.n_tok = 1;
        check_down_rows(S.L, down_weights, first_hq, single, down_exact);
    }
    for (int groups : {24, 25, 32, 33, 3, 0}) {
        a.k = std::max(K, groups);
        std::vector<int32_t> routes(a.k, N - 1);
        if (groups >= 24) std::iota(routes.begin(), routes.end(), 0);
        if (groups == 3) routes = {-1, 4, N, 4, 1, N - 1, 1, N - 1, 4, 0};
        ck(cudaMemcpy(S.dst, routes.data(), a.k * 4, cudaMemcpyHostToDevice), "edge ids");
        ck(cudaMemsetAsync(plan, 0xff, sizeof(*plan), s), "stale plan");
        ck(cudaMemsetAsync(S.out, 0xff, a.k * H * 4, s), "stale rows");
        ck(cudaMemsetAsync(S.scr, 0xff, S.scr_bytes, s), "stale scratch");
        k::dec_moe_glue(S.L, a, S.scr, S.out, a.k, s);
        ck(cudaStreamSynchronize(s), "one-token glue");
        k::DmPlan P;
        ck(cudaMemcpy(&P, plan, sizeof P, cudaMemcpyDeviceToHost), "plan");
        std::vector<uint32_t> got(a.k * H);
        ck(cudaMemcpy(got.data(), S.out, got.size() * 4, cudaMemcpyDeviceToHost), "rows");
        const auto hq = gu == 23 ? read_hq(a.k, groups) : std::vector<uint8_t>{};
        bool ok = P.counts[0] == groups && P.counts[1] == groups && P.start[groups] == groups;
        int g = 0;
        for (int i = 0; i < a.k; ++i) {
            const int id = routes[i];
            const auto here = routes.begin() + i;
            const bool live = id >= 0 && id < N && table[id] && std::find(routes.begin(), here, id) == here;
            if (live) {
                ok &= P.start[g] == g && P.ptr[g] == table[id] && P.dst[g] == i && P.tok[g] == 0;
                if (gu == 23)
                    ok &= !std::memcmp(hq.data() + g * hstride, edge_ref.data() + id % S.n_blobs * hstride, hstride);
                ++g;
            }
            for (int j = 0; j < H; ++j)
                ok &= got[i * H + j] == (live ? rows[(id % S.n_blobs) * H + j] : 0xffffffffu);
        }
        if (!ok || g != groups) { std::printf("%s one-token plan or rows, %d groups  FAIL\n", name_of(gu), groups); ++g_fail; }
    }
    cudaFree(plan);
    cudaFree(ptab);
    const auto dots = gu == 23 ? iq4_dots(S.L, weights, xq, T) : std::vector<double>{};
    double maxabs = 0, maxref = 0, maxrounded = 0;
    for (int r = 0; r < 2 * FF; ++r)
        for (int t = 0; t < T; ++t) {
            double rounded = 0;
            const double ref = gu == 23 ? dots[t * 2 * FF + r]
                                        : iq3_dot(weights.data() + r * S.L.gu_row, xq.data() + t * stride, H, rounded);
            const double got = first[(r / FF * T + t) * FF + r % FF];
            exact &= std::isfinite(got);
            maxabs = std::max(maxabs, std::fabs(got - ref));
            maxref = std::max(maxref, std::fabs(ref));
            if (gu == 18) maxrounded = std::max(maxrounded, std::fabs(got - rounded));
        }
    const uint64_t expected = gu == 23 ? 0x8432f073b45ead75ull : 0x4cc94b6f42bdd515ull;
    double packerr = 0, packref = 0;
    const bool valid = gu == 18 || (check_packed_swiglu(dots, first_hq, T, FF, packerr, packref) && packref > 0);
    const bool ok = exact && valid && hash == expected && maxref > 0 && (gu == 23 ? maxabs : maxrounded) < 1e-5 * maxref;
    std::printf("%s glue gate/up%s: v1, widths and positions %s, hash %016llx, CPU max abs %.6e, "
                "max abs / max ref %.6e", name_of(gu), gu == 23 ? "+SwiGLU" : "", exact ? "bitwise" : "DIFF",
                (unsigned long long) hash, maxabs, maxabs / maxref);
    if (gu == 18) std::printf(", with integer truncation %.6e", maxrounded);
    else std::printf(", packed CPU max abs %.6e, max abs / max ref %.6e", packerr, packerr / packref);
    std::printf("  %s\n", ok ? "PASS" : "FAIL");
    g_fail += !ok;
}

// dec_moe_glue (the engine's gate/up + SwiGLU + down launches with the plan built inside) on synthetic experts: T tokens
// route to top-10 experts drawn from a pool of `pool` (so about `pool` distinct experts a window), 48 layers each with its
// own copies of the pool's blobs.  Checks every layer's rows bitwise against native_expert_grouped on the plan the glue
// wrote, then times the 48 calls in a graph.  The launches cover n_ff 640 and the down formats IQ4_NL / Q2_0
// (dec_moe_formats_ok); any other shape is refused.
void glue_bench(cudaStream_t s, std::mt19937& rng, int gu, int dt, int ff, int T, int pool, int rounds,
                bool mess = false, int up = -1) {
    const int64_t H = 2560;
    if (!k::dec_moe_formats_ok(gu, dt, H, ff, up)) {
        std::printf("glue %s/%s ff %d: not a shape the glue launches cover  FAIL\n", name_of(gu), name_of(dt), ff);
        ++g_fail;
        return;
    }
    const int KK = 10, NEXP = 256, NL = 48;
    Setup S(gu, dt, H, ff, T, KK, pool, rng, s, up);
    std::vector<int32_t> ids((size_t) T * KK);
    {
        std::vector<int> ord(pool);
        for (int t = 0; t < T; ++t) {
            std::iota(ord.begin(), ord.end(), 0);
            std::shuffle(ord.begin(), ord.end(), rng);
            for (int j = 0; j < KK; ++j) ids[(size_t) t * KK + j] = ord[j % pool] * 3 + 1;   // expert id e = 3 * blob + 1
            if (mess) {   // repeats within the token, ids outside the table, ids no blob holds
                int32_t* r = &ids[(size_t) t * KK];
                r[2] = r[1];
                r[5] = r[0];
                r[6] = NEXP + 3;
                r[8] = -1;
                if (t % 2) r[9] = r[3];
                if (t > 0) r[4] = ids[(size_t) (t - 1) * KK + 4];   // the same id in two tokens
                if (t % 3 == 2) r[7] = 2;   // not a blob's id
            }
        }
    }
    int32_t* d_ids = dalloc<int32_t>(ids.size());
    ck(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    uint8_t* arena = dalloc<uint8_t>(S.slot * (size_t) NL * pool);
    std::vector<unsigned long long*> ptab(NL);
    for (int l = 0; l < NL; ++l) {
        std::vector<unsigned long long> p(NEXP, 0ull);
        for (int b = 0; b < pool; ++b) {
            uint8_t* d = arena + S.slot * (size_t) (l * pool + b);
            ck(cudaMemcpy(d, S.blobs + S.slot * (size_t) b, S.L.bytes, cudaMemcpyDeviceToDevice), "blob copy");
            if (b % 5 != 4) p[b * 3 + 1] = (unsigned long long) d;   // every fifth expert is not resident (its entries are skipped)
        }
        ptab[l] = dalloc<unsigned long long>(NEXP);
        ck(cudaMemcpy(ptab[l], p.data(), NEXP * 8, cudaMemcpyHostToDevice), "ptab");
    }
    k::DmPlan* plan = dalloc<k::DmPlan>(1);
    const int n = T * KK;
    float* out = dalloc<float>((size_t) k::kDmCap * H);
    float* ref = dalloc<float>((size_t) k::kDmCap * H);
    auto glue = [&](int l) {
        k::DmGlueArgs a;
        a.ids = d_ids; a.ptab = ptab[l]; a.n_tok = T; a.k = KK; a.n_expert = NEXP; a.plan = plan; a.xq = S.xq;
        k::dec_moe_glue(S.L, a, S.scr, out, n, s);
    };
    std::vector<uint32_t> h_out((size_t) n * H), h_ref((size_t) n * H);
    size_t bad = 0;
    int ngroups = 0;
    for (int l = 0; l < NL; l += 7) {
        ck(cudaMemset(out, 0xFF, (size_t) n * H * 4), "memset");
        ck(cudaMemset(ref, 0xFF, (size_t) n * H * 4), "memset");
        glue(l);
        ck(cudaStreamSynchronize(s), "glue");
        k::DmPlan P;
        ck(cudaMemcpy(&P, plan, sizeof P, cudaMemcpyDeviceToHost), "plan");
        ngroups = P.counts[0];
        {   // the plan against the plain grouping: groups in order of first appearance, entries in routing order
            std::vector<int> gid;
            std::vector<std::vector<int>> mem;
            std::vector<unsigned long long> ptr_h(NEXP);
            ck(cudaMemcpy(ptr_h.data(), ptab[l], NEXP * 8, cudaMemcpyDeviceToHost), "ptab");
            int nvalid = 0;
            for (int i = 0; i < n; ++i) {
                if (ids[i] < 0 || ids[i] >= NEXP || ptr_h[ids[i]] == 0) continue;
                bool again = false;   // a repeat within the token is skipped
                for (int j = i / KK * KK; j < i; ++j) again |= ids[j] == ids[i];
                if (again) continue;
                ++nvalid;
                size_t g = 0;
                while (g < gid.size() && gid[g] != ids[i]) ++g;
                if (g == gid.size()) { gid.push_back(ids[i]); mem.emplace_back(); }
                mem[g].push_back(i);
            }
            size_t pbad = P.counts[0] != (int) gid.size() || P.counts[1] != nvalid;
            int pos = 0;
            for (size_t g = 0; g < gid.size() && !pbad; ++g) {
                pbad += P.start[g] != pos || P.ptr[g] != ptr_h[gid[g]];
                for (int i : mem[g]) { pbad += P.dst[pos] != i || P.tok[pos] != i / KK; ++pos; }
            }
            if (pbad) { std::printf("  plan differs from the plain grouping at layer %d  FAIL\n", l); ++g_fail; }
        }
        k::native_expert_grouped(S.L, plan->ptr, plan->start, (const int32_t*) plan, plan->dst, plan->tok, n, n, S.xq,
                                 S.scr, ref, s);
        ck(cudaStreamSynchronize(s), "ref");
        ck(cudaMemcpy(h_out.data(), out, h_out.size() * 4, cudaMemcpyDeviceToHost), "out");
        ck(cudaMemcpy(h_ref.data(), ref, h_ref.size() * 4, cudaMemcpyDeviceToHost), "ref");
        for (int e = 0; e < P.counts[1]; ++e)
            for (int64_t c = 0; c < H; ++c) bad += h_out[(size_t) P.dst[e] * H + c] != h_ref[(size_t) P.dst[e] * H + c];
    }
    std::printf("glue %s%s%s/%s T %d pool %d (%d groups): rows vs native_expert_grouped: %s (%zu differ)\n", name_of(gu),
                up >= 0 ? "+" : "", up >= 0 ? name_of(up) : "", name_of(dt), T, pool, ngroups, bad ? "FAIL" : "bitwise equal",
                bad);
    g_fail += bad != 0;
    cudaGraph_t g;
    cudaGraphExec_t ge;
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture");
    for (int l = 0; l < NL; ++l) glue(l);
    ck(cudaStreamEndCapture(s, &g), "capture");
    ck(cudaGraphInstantiate(&ge, g, 0), "instantiate");
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    std::vector<float> t;
    for (int i = 0; i < 20 + rounds; ++i) {
        const float us = launch_us(s, ge, e0, e1);
        if (i >= 20) t.push_back(us);
    }
    const double bytes = (double) ngroups * S.L.bytes;
    const float md = median(t);
    std::printf("  glue bench: %.2f us per call (median of %d graphs of 48; %d groups, %.1f MB of experts, %.0f GB/s)\n", md,
                rounds, ngroups, bytes / 1e6, bytes / md / 1e3);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    for (auto* p : ptab) cudaFree(p);
    cudaFree(arena); cudaFree(d_ids); cudaFree(plan); cudaFree(out); cudaFree(ref);
}

}  // namespace

int main(int argc, char** argv) {
    bool exclusive = false, do_bench = false, gu2 = false, do_glue = false, glue_one = false, iq4_gs = false;
    bool glue_iq3 = false, glue_iq4 = false, glue_down = false;
    int glue_t = 3, glue_pool = 22;
    BenchOptions bo;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--glue") { bo.down = 20; bo.ff = 640; }   // the shape the glue launches cover
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto num = [&](int& dst) { if (i + 1 < argc) dst = std::atoi(argv[++i]); };
        if (a == "--exclusive-cuda") exclusive = true;
        else if (a == "--glue-iq3") glue_iq3 = true;
        else if (a == "--glue-iq4") glue_iq4 = true;
        else if (a == "--glue-down") glue_down = true;
        else if (a == "--iq4-gs") iq4_gs = true;
        else if (a == "--bench") do_bench = true;
        else if (a == "--glue") do_glue = true;
        else if (a == "--glue-t") { num(glue_t); glue_one = true; }
        else if (a == "--glue-pool") num(glue_pool);
        else if (a == "--exp" && i + 1 < argc) {   // --exp NAME=V
            const std::string kv = argv[++i];
            const size_t eq = kv.find('=');
            if (eq != std::string::npos) qwada::core::diagnostics().exp[kv.substr(0, eq)] = std::atof(kv.c_str() + eq + 1);
        }
        else if (a == "--gu2") gu2 = true;   // also check the gate/up pair kernel (2560-value rows only)
        else if (a == "--bench-gu") { num(bo.gu); glue_one = true; }
        else if (a == "--bench-down") { num(bo.down); glue_one = true; }
        else if (a == "--bench-ff") { num(bo.ff); glue_one = true; }
        else if (a == "--bench-h") num(bo.h);
        else if (a == "--bench-t") num(bo.t);
        else if (a == "--bench-gy") num(bo.gy);
        else if (a == "--bench-phase") num(bo.phase);
        else if (a == "--bench-sizes" && i + 1 < argc) bo.sizes = argv[++i];
        else if (a == "--bench-ab" && i + 1 < argc) bo.ab = argv[++i];
        else {
            std::printf("usage: native_grouped_parity [--exclusive-cuda] [--iq4-gs] [--glue-iq3] [--glue-iq4] [--glue-down] [--gu2] [--glue [--glue-t N] [--glue-pool N]] [--bench [--bench-gu N] "
                        "[--bench-down N] [--bench-ff N] [--bench-h N] [--bench-t N] [--bench-gy N] [--bench-phase N] [--bench-sizes LIST] [--bench-ab gu2|gs]]\n");
            return 2;
        }
    }
    if (exclusive && !qwada::test::claim_cuda()) return 1;
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(316);
    if (glue_iq3 || glue_iq4 || glue_down) {
        if (glue_iq3) check_glue_projections(s, 18, do_bench);
        if (glue_iq4) check_glue_projections(s, 23, do_bench);
        if (glue_down) for (int dt : {6, 20}) check_glue_projections(s, 23, do_bench, dt);
        cudaStreamDestroy(s);
        return g_fail ? 1 : 0;
    }
    if (do_glue) {   // only the engine-shaped glue call: no format sweep
        if (glue_one) {   // one configuration, as the options give it
            glue_bench(s, rng, bo.gu, bo.down, bo.ff, glue_t, glue_pool, 60);
        } else {   // every format pair the launches cover, every window width
            check_glue_projections(s, 18, false);
            for (int dt : {6, 20}) check_glue_projections(s, 23, false, dt);
            for (int gu : {16, 17, 18, 21, 22, 23, 42})
                for (int dt : {20, 42, 6})
                    for (int T = 1; T <= k::kVerifyMaxT; ++T) glue_bench(s, rng, gu, dt, 640, T, glue_pool, 20);
            for (int T = 1; T <= k::kVerifyMaxT; ++T) glue_bench(s, rng, 21, 20, 640, T, glue_pool, 20, true);   // odd ids
            // a layer of IQ2_S gate with IQ2_XXS up (UD-IQ1_S)
            for (int T = 1; T <= k::kVerifyMaxT; ++T) glue_bench(s, rng, 22, 42, 640, T, glue_pool, 20, T == 5, 16);
            // Every resident expert has an eight-entry group and a tail.
            for (int dt : {6, 20}) glue_bench(s, rng, 23, dt, 640, 9, 10, 20);
        }
        std::printf("native_grouped_parity: %d failures\n", g_fail);
        return g_fail ? 1 : 0;
    }
    check_iq4_gs(s, 2048, 512, 12, 0x49c37855648a4a70ull);
    check_iq4_gs(s, 2560, 640, 6, 0x30a6a4226f3a87d9ull);
    check_q4_down(s, 0x980b64e279eb08fcull);
    if (iq4_gs) {
        if (do_bench) {
            bench_iq4_gs(s, 2048, 512, 12, 8);
            bench_iq4_gs(s, 2560, 640, 6, 10);
        }
        cudaStreamDestroy(s);
        return g_fail ? 1 : 0;
    }
    for (int gu : {16, 17, 18, 21, 22, 23, 29, 42, 10, 11, 12, 13, 14, 8})        // GU_FMTS
        for (int dt : {20, 23, 42, 7, 6, 8, 10, 11, 18}) check(gu, dt, 512, 256, s, rng);   // D_FMTS; 256-value blocks: n_ff % 256
    check(14, 8, 2560, 640, s, rng);                                    // Q6_K gate/up, a model's shape
    for (int gu : {22, 18, 23}) check(gu, 6, 2560, 640, s, rng);        // Q5_0 down at a model's shape
    for (int dt : {10, 11, 18, 22, 16, 17, 19}) check(19, dt, 5120, 2304, s, rng);   // 5120 x 2304 experts: IQ1_S gate/up, K-quant / i-quant down
    for (int gu : {16, 17, 18, 21, 22, 42}) check(gu, 10, 5120, 2304, s, rng);   // the gate/up pair kernel at 5120-value rows
    check(40, 40, 512, 256, s, rng);                                    // NVFP4: its own pair, with the scale tail
    check(21, 20, 2560, 640, s, rng);                                   // a model's shapes
    check(40, 40, 2560, 640, s, rng);
    check(21, 23, 2560, 768, s, rng);
    check(18, 20, 2560, 640, s, rng);
    check(18, 20, 512, 256, s, rng, 12);                                // groups of more than 8 entries
    for (int gu : {16, 17, 18, 19, 21, 22, 23, 29, 42, 10, 11, 12, 13, 6})   // the fused gate/up + SwiGLU kernel
        check(gu, 12, 2048, 512, s, rng);
    check(40, 40, 2048, 512, s, rng);
    check(23, 12, 2048, 512, s, rng, 12);                               // fused, groups of more than 8 entries
    // one token: groups of one entry each, as a one-token window passes them
    for (int dt : {20, 23, 42, 7, 6, 8, 10, 11, 18, 12, 14}) check(23, dt, 512, 256, s, rng, 1, 12);
    check(23, 12, 2048, 512, s, rng, 1, 12);                            // Qwen4-35B-A3B's experts
    check(40, 40, 2048, 512, s, rng, 1, 12);
    for (int dt : {20, 23, 6}) check(21, dt, 2560, 640, s, rng, 1, 12);   // the n_ff 640 paths and one beside them
    check(12, 14, 2048, 512, s, rng, 12);
    check(29, 6, 2560, 640, s, rng);                                    // fused at 2560-value rows (IQ4_XS above)
    check(23, 12, 2048, 512, s, rng, 8);
    check_positions(s, rng);
    {   // --gu2: the new launches take native_gu2_kernel (2560-value rows only), v1 the multi kernel
        if (gu2) {
            for (int gu : {16, 17, 18, 21, 22, 42})
                for (int dt : {20, 42, 6}) check(gu, dt, 2560, 640, s, rng, gu == 18 ? 8 : 6);
            check(22, 20, 2560, 512, s, rng, 3);
        }
    }
    {   // Reuse a Q4_K tile across group strides, full tiles and short tails.
        std::mt19937 tile_rng(316);
        Setup S(23, 12, 2048, 512, 12, 8, 10, tile_rng, s);
        S.plan_sizes({8, 1, 5, 2, 6, 3, 7, 4, 9, 11}, 7, tile_rng);
        const auto ref = S.result(true, 0, 0, s);
        for (int gy : {1, 2, 3, 8}) {
            if (S.result(false, gy, 0x7F, s) != ref) {
                std::printf("IQ4_XS/Q4_K mixed groups: grid_groups %d FAIL\n", gy);
                ++g_fail;
            }
        }
    }
    if (do_bench) bench(s, rng, bo);
    std::printf("native_grouped_parity: %d failures\n", g_fail);
    std::fflush(stdout);
    cudaStreamDestroy(s);
    return g_fail ? 1 : 0;
}
