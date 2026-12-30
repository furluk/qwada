// prefill_mmq_in_place_test - MMQ reading each expert where it lies (mmq::Product::w_expert) against the path it
// replaces, the same products over a group buffer the experts were gathered into: bitwise equal gate/up and down
// outputs.  Random native blobs ([gate | up | down], each in its own allocation) at Qwen4-35B-A3B's widths: gate/up
// IQ4_XS with a Q4_K down, and a layer whose up rows have their own type (IQ3_S gate, IQ4_XS up: a product per half).
// One group of 16 experts in expert_mmq.cpp's sequence (q8_1 of the activations, gate/up, SwiGLU, q8_1 of H, down) with
// skewed routing (experts with no rows, with one, with several tiles); every other expert in place, then all of them.
// The gathered outputs are checked against a double-precision reference (the weights dequantized by ggml's to_float)
// on a fifth of the rows: relative RMS 2e-2, worst row 0.1, the bounds the MMQ formats meet.  exact_width: true where
// the rows are whole 256-value tiles, false at 640 values of a 32-value block type.  Then a microbench line: one layer
// at a 16384-token chunk (256 experts, top 8, 16 groups) - gathers and products against products in place.
// --no-bench.  Exit 77 without a CUDA device.
#include "../exclusive_cuda.hpp"
#include "qwada/models/qwen4exp/shape.hpp"
#include "qwada/models/qwen4exp/prefill/moe_fused.hpp"
#include "qwada/prefill/moe_mmq.hpp"

#include "qwada/ggml/ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace mmq = qwada::prefill::mmq;
namespace Q4 = qwada::models::qwen4exp;

constexpr int N = Q4::kA3b.embd, FF = Q4::kA3b.ff, K = Q4::kA3b.top_k, GROUP = 16;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc(&p, std::max<size_t>(n, 16)), "cudaMalloc"); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <typename T> T* as() const { return (T*) p; }
};

// Uploads and waits: cudaMemcpy from pageable memory may return before the bytes are on the card, and other streams read them.
void put(void* to, const void* from, size_t n, const char* what) {
    ck(cudaMemcpy(to, from, n, cudaMemcpyHostToDevice), what);
    ck(cudaStreamSynchronize(nullptr), what);
}

size_t al16(size_t n) { return (n + 15) / 16 * 16; }

// One layer's formats and the blob layout they give: gate rows, up rows, down rows, each 16-byte aligned.
struct Fmt {
    ggml_type gt, ut, dt;
    const char* name;
    size_t gb = 0, ub = 0, db = 0, up_off = 0, down_off = 0, bytes = 0, gub = 0;
    void layout() {
        gb = mmq::matrix_bytes(gt, FF, N);
        ub = mmq::matrix_bytes(ut, FF, N);
        db = mmq::matrix_bytes(dt, N, FF);
        up_off = al16(gb);
        down_off = up_off + al16(ub);
        bytes = down_off + al16(db);
        gub = mmq::gu_slot_bytes(gt, ut, FF, N);
    }
};

// random codes, block scales d (and Q4_K's dmin) in a range that keeps the products of unit activations near 1
void fill_matrix(uint8_t* m, ggml_type t, int rows, int cols, std::mt19937& rng) {
    const size_t bs = ggml_type_size(t), nb = (size_t) rows * (size_t) (cols / ggml_blck_size(t));
    std::uniform_int_distribution<int> byte(0, 255);
    const float lo = t == GGML_TYPE_IQ4_XS ? 0.00005f : t == GGML_TYPE_Q4_K ? 0.00003f : 0.0004f;
    std::uniform_real_distribution<float> sc(lo, 6.0f * lo);
    for (size_t i = 0; i < nb * bs; ++i) m[i] = (uint8_t) byte(rng);
    for (size_t b = 0; b < nb; ++b) {
        const ggml_fp16_t h = ggml_fp32_to_fp16(sc(rng));
        std::memcpy(m + b * bs, &h, 2);
        if (t == GGML_TYPE_Q4_K) {
            const ggml_fp16_t hm = ggml_fp32_to_fp16(sc(rng));
            std::memcpy(m + b * bs + 2, &hm, 2);
        }
    }
}

std::vector<uint8_t> make_blob(const Fmt& f, std::mt19937& rng) {
    std::vector<uint8_t> b(f.bytes, 0);
    fill_matrix(b.data(), f.gt, FF, N, rng);
    fill_matrix(b.data() + f.up_off, f.ut, FF, N, rng);
    fill_matrix(b.data() + f.down_off, f.dt, N, FF, rng);
    return b;
}

// The group's buffers and the experts' blobs on the device.
struct Group {
    const Fmt& f;
    int E;
    int64_t rows;
    std::vector<Dev*> blob;
    Dev grp_gu, grp_d, xq, gu, h, hq, d, bounds, rel;
    Group(const Fmt& f, int E, int64_t rows)
        : f(f), E(E), rows(rows), grp_gu(GROUP * f.gub + 4096), grp_d(GROUP * f.db + 4096), xq(mmq::q8_bytes(rows, N)),
          gu((size_t) rows * 2 * FF * 4), h((size_t) rows * FF * 4), hq(mmq::q8_bytes(rows, FF)), d((size_t) rows * N * 4),
          bounds((size_t) (E + 1) * 4), rel((size_t) (E / GROUP) * (GROUP + 1) * 4) {}
    ~Group() {
        for (Dev* b : blob) delete b;
    }
};

// One layer in expert_mmq.cpp's sequence; `in_place(e)`: expert e is read where it lies, the others are gathered.
template <class InPlace>
void layer(Group& g, const std::vector<int32_t>& bounds, cudaStream_t s, mmq::Context& ctx, InPlace in_place, bool gather = true, bool pack = false) {
    const Fmt& f = g.f;
    for (int e0 = 0; e0 < g.E; e0 += GROUP) {
        const int n = std::min(GROUP, g.E - e0);
        bool table = false;
        const uint8_t* at[GROUP] = {};
        for (int q = 0; q < n; ++q) {
            const uint8_t* b = g.blob[(size_t) (e0 + q)]->as<uint8_t>();
            if (in_place(e0 + q)) {
                at[q] = b;
                table = true;
            } else if (gather) {
                mmq::gather_native(b, b + f.up_off, f.gb, b + f.down_off, f.db, g.grp_gu.as<uint8_t>() + q * f.gub,
                                   g.grp_d.as<uint8_t>() + q * f.db, s, nullptr, nullptr, f.ub);
            }
        }
        if (!table) {
            ck(cudaMemsetAsync(g.grp_gu.as<uint8_t>() + n * f.gub, 0, 4096, s), "tail");
            ck(cudaMemsetAsync(g.grp_d.as<uint8_t>() + n * f.db, 0, 4096, s), "tail");
        }
        const auto place = [&](mmq::Product& p, uint8_t* grp, size_t stride, size_t slot_at, size_t blob_at) {
            if (table)
                for (int q = 0; q < n; ++q)
                    p.w_expert[q] = at[q] != nullptr ? at[q] + blob_at : grp + (size_t) q * stride + slot_at;
        };
        int64_t maxr = 0;
        for (int q = 0; q < n; ++q) maxr = std::max<int64_t>(maxr, bounds[(size_t) (e0 + q + 1)] - bounds[(size_t) (e0 + q)]);
        const int64_t r0 = bounds[(size_t) e0], nr = bounds[(size_t) (e0 + n)] - r0;
        if (nr == 0) continue;
        mmq::Product gu;
        gu.w = g.grp_gu.p; gu.type = f.gt; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = f.gub;
        gu.n = n; gu.xq = g.xq.p; gu.bounds = g.bounds.as<int32_t>() + e0;
        gu.total_rows = g.rows; gu.max_rows = maxr; gu.dst = g.gu.as<float>(); gu.ld_dst = 2 * FF;
        place(gu, g.grp_gu.as<uint8_t>(), f.gub, 0, 0);
        if (f.ut != f.gt) {
            gu.w_rows = FF;
            ctx.run(gu, s);
            gu.w = g.grp_gu.as<uint8_t>() + f.gb; gu.type = f.ut; gu.dst = g.gu.as<float>() + FF;
            place(gu, g.grp_gu.as<uint8_t>(), f.gub, f.gb, f.up_off);
        }
        ctx.run(gu, s);
        if (pack) {
            mmq::swiglu_quantize(g.gu.as<float>() + r0 * 2 * FF, g.hq.p, f.dt, nr, FF, s);
        } else {
            mmq::swiglu(g.gu.as<float>() + r0 * 2 * FF, g.h.as<float>() + r0 * FF, nr, FF, false, s);
            mmq::quantize(g.h.as<float>() + r0 * FF, nullptr, g.hq.p, f.dt, FF, FF, nr, s);
        }
        mmq::Product dn;
        dn.w = g.grp_d.p; dn.type = f.dt; dn.w_rows = N; dn.w_cols = FF; dn.expert_bytes = f.db;
        dn.n = n; dn.xq = g.hq.p; dn.bounds = g.rel.as<int32_t>() + (e0 / GROUP) * (GROUP + 1);
        dn.total_rows = nr; dn.max_rows = maxr; dn.dst = g.d.as<float>() + r0 * N; dn.ld_dst = N;
        place(dn, g.grp_d.as<uint8_t>(), f.db, 0, f.down_off);
        ctx.run(dn, s);
    }
}

void upload_bounds(Group& g, const std::vector<int32_t>& bounds) {
    put(g.bounds.p, bounds.data(), bounds.size() * 4, "bounds");
    std::vector<int32_t> rel;
    for (int e0 = 0; e0 < g.E; e0 += GROUP)
        for (int q = 0; q <= GROUP; ++q)
            rel.push_back(bounds[(size_t) std::min(g.E, e0 + q)] - bounds[(size_t) e0]);
    put(g.rel.p, rel.data(), rel.size() * 4, "rel bounds");
}

std::vector<float> fetch(const Dev& d, size_t n) {
    std::vector<float> v(n);
    ck(cudaMemcpy(v.data(), d.p, n * 4, cudaMemcpyDeviceToHost), "fetch");
    return v;
}

int parity(const Fmt& f0, cudaStream_t s) {
    Fmt f = f0;
    f.layout();
    std::mt19937 rng(17);
    constexpr int T = 256;
    // routing: K distinct experts of 16 per token, skewed to the first three; experts 4 and 11 get none, 7 one row
    std::vector<int32_t> picks;
    std::vector<std::vector<int>> rows_of(GROUP);
    for (int t = 0; t < T; ++t) {
        std::vector<int> pick;
        while ((int) pick.size() < K) {
            int e = (int) (rng() % 4) != 0 && pick.size() < 3 ? (int) (rng() % 3) : (int) (rng() % GROUP);
            if (e == 4 || e == 11 || (e == 7 && !rows_of[7].empty())) continue;
            if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
        }
        picks.insert(picks.end(), pick.begin(), pick.end());
        for (int e : pick) rows_of[(size_t) e].push_back(t);
    }
    std::vector<int32_t> bounds(GROUP + 1, 0), tok;
    for (int e = 0; e < GROUP; ++e) {
        for (int t : rows_of[(size_t) e]) tok.push_back(t);
        bounds[(size_t) e + 1] = (int32_t) tok.size();
    }
    const int64_t R = (int64_t) tok.size();
    std::vector<float> x((size_t) T * N);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : x) v = nd(rng);
    std::vector<float> xs((size_t) R * N);
    for (int64_t r = 0; r < R; ++r) std::memcpy(xs.data() + r * N, x.data() + (size_t) tok[(size_t) r] * N, N * 4);

    Group g(f, GROUP, R);
    std::vector<std::vector<uint8_t>> host;
    for (int e = 0; e < GROUP; ++e) {
        host.push_back(make_blob(f, rng));
        g.blob.push_back(new Dev(f.bytes));
        put(g.blob.back()->p, host.back().data(), f.bytes, "blob");
    }
    upload_bounds(g, bounds);
    Dev xd((size_t) R * N * 4);
    put(xd.p, xs.data(), xs.size() * 4, "x");
    mmq::quantize(xd.as<float>(), nullptr, g.xq.p, f.gt, N, N, R, s);
    mmq::Context ctx;

    const auto run = [&](auto in_place) {
        ck(cudaMemsetAsync(g.gu.p, 0, (size_t) R * 2 * FF * 4, s), "clear");
        ck(cudaMemsetAsync(g.d.p, 0, (size_t) R * N * 4, s), "clear");
        ck(cudaMemsetAsync(g.grp_gu.p, 0xff, GROUP * f.gub, s), "poison");   // a slot read but not gathered shows
        ck(cudaMemsetAsync(g.grp_d.p, 0xff, GROUP * f.db, s), "poison");
        layer(g, bounds, s, ctx, in_place);
        ck(cudaStreamSynchronize(s), "layer");
        return std::make_pair(fetch(g.gu, (size_t) R * 2 * FF), fetch(g.d, (size_t) R * N));
    };
    const auto ref = run([](int) { return false; });
    const auto half = run([](int e) { return e % 2 == 1; });
    auto all = run([](int) { return true; });
    int bad = 0;
    const auto same = [&](const std::vector<float>& a, const std::vector<float>& b, const char* what) {
        const bool eq = a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
        std::printf("%s %-28s %s\n", eq ? "ok  " : "FAIL", f.name, what);
        bad += !eq;
    };
    same(ref.first, half.first, "gate/up, half in place");
    same(ref.second, half.second, "down, half in place");
    same(ref.first, all.first, "gate/up, all in place");
    same(ref.second, all.second, "down, all in place");

    if (f.gt == f.ut) {
        // Check the same rows in different token orders, including a partial last tile.
        mmq::Resident table{};
        for (int e = 0; e < GROUP; ++e) table.blob[e] = g.blob[e]->as<uint8_t>();
        Dev ids(R * 4), slots(R * 4), src(R * 4), hist(GROUP * 4);
        std::vector<int32_t> row(R), next = bounds;
        for (int i = 0; i < R; ++i) row[i] = next[picks[i]]++;
        for (int tokens : {T, T - 1, 33}) {
            std::rotate(picks.begin(), picks.begin() + K, picks.end());
            std::rotate(row.begin(), row.begin() + K, row.end());
            std::rotate(x.begin(), x.begin() + N, x.end());
            const int nr = tokens * K;
            put(xd.p, x.data(), x.size() * 4, "tokens");
            put(ids.p, picks.data(), nr * 4, "ids");
            ck(cudaMemsetAsync(hist.p, 0, GROUP * 4, s), "hist");
            qwada::prefill::fused::group(ids.as<int32_t>(), nr, K, GROUP, g.h.p, slots.as<int32_t>(),
                                         src.as<int32_t>(), s, hist.as<uint32_t>(), &table);
            mmq::quantize(xd.as<float>(), src.as<int32_t>(), g.xq.p, f.gt, N, N, nr, s);
            mmq::resident_products(table, GROUP, nr, N, FF, f.down_off, g.xq.p, g.gu.as<float>(), g.hq.p,
                                   g.d.as<float>(), s);
            ck(cudaStreamSynchronize(s), "resident");
            std::vector<int32_t> slot(nr), counts(GROUP);
            ck(cudaMemcpy(slot.data(), slots.p, nr * 4, cudaMemcpyDeviceToHost), "slots");
            ck(cudaMemcpy(counts.data(), hist.p, GROUP * 4, cudaMemcpyDeviceToHost), "counts");
            for (int i = 0; i < nr; ++i) --counts[picks[i]];
            if (counts != std::vector<int32_t>(GROUP)) throw std::runtime_error("resident histogram");
            const auto compare = [&](const Dev& d, const std::vector<float>& reference,
                                     std::vector<float>& ordered, int width, const char* name) {
                const auto out = fetch(d, (size_t) nr * width);
                double peak = 0, delta = 0;
                for (int i = 0; i < nr; ++i) {
                    if (slot[i] < 0 || slot[i] >= nr) throw std::runtime_error("resident slot");
                    for (int c = 0; c < width; ++c) {
                        const double v = reference[row[i] * width + c], w = out[slot[i] * width + c];
                        if (!std::isfinite(w)) throw std::runtime_error("nonfinite resident result");
                        if (tokens == T) ordered[row[i] * width + c] = (float) w;
                        peak = std::max(peak, std::abs(v));
                        delta = std::max(delta, std::abs(v - w));
                    }
                }
                std::printf("resident %s %d tokens max abs %.6g, relative to peak %.6g\n", name, tokens, delta, delta / peak);
                bad += delta > 1e-5 * peak;
            };
            compare(g.gu, ref.first, all.first, 2 * FF, "gate/up");
            compare(g.d, ref.second, all.second, N, "down");
        }
    }

    // Compare the full resident result (or the mixed-format in-place path) to CPU dots.
    double gu_err = 0, gu_peak = 0, d_err = 0, d_peak = 0;
    const auto* tg = ggml_get_type_traits(f.gt);
    const auto* tu = ggml_get_type_traits(f.ut);
    const auto* td = ggml_get_type_traits(f.dt);
    double e_gu = 0, n_gu = 0, e_d = 0, n_d = 0, worst = 0;
    std::vector<float> wg((size_t) FF * N), wu((size_t) FF * N), wd((size_t) N * FF);
    for (int e = 0; e < GROUP; ++e) {
        const uint8_t* b = host[(size_t) e].data();
        const size_t gr = f.gb / FF, ur = f.ub / FF, dr = f.db / N;
        for (int r = 0; r < FF; ++r) tg->to_float(b + r * gr, wg.data() + (size_t) r * N, N);
        for (int r = 0; r < FF; ++r) tu->to_float(b + f.up_off + r * ur, wu.data() + (size_t) r * N, N);
        for (int r = 0; r < N; ++r) td->to_float(b + f.down_off + r * dr, wd.data() + (size_t) r * FF, FF);
        for (int64_t row = bounds[(size_t) e]; row < bounds[(size_t) e + 1]; ++row) {
            if (row % 5 != 0 && row != bounds[(size_t) e]) continue;   // every expert's first row, and every fifth
            const float* xr = xs.data() + row * N;
            std::vector<double> hh(FF);
            double re = 0, rn = 0;
            for (int k = 0; k < FF; ++k) {
                double gs = 0, us = 0;
                for (int c = 0; c < N; ++c) {
                    gs += (double) wg[(size_t) k * N + c] * xr[c];
                    us += (double) wu[(size_t) k * N + c] * xr[c];
                }
                const double mg = all.first[(size_t) row * 2 * FF + k], mu = all.first[(size_t) row * 2 * FF + FF + k];
                gu_err = std::max({gu_err, std::abs(mg - gs), std::abs(mu - us)});
                gu_peak = std::max({gu_peak, std::abs(gs), std::abs(us)});
                e_gu += (mg - gs) * (mg - gs) + (mu - us) * (mu - us);
                n_gu += gs * gs + us * us;
                hh[(size_t) k] = gs / (1.0 + std::exp(-gs)) * us;
            }
            for (int c = 0; c < N; ++c) {
                double ds = 0;
                for (int k = 0; k < FF; ++k) ds += (double) wd[(size_t) c * FF + k] * hh[(size_t) k];
                const double md = all.second[(size_t) row * N + c];
                d_err = std::max(d_err, std::abs(md - ds));
                d_peak = std::max(d_peak, std::abs(ds));
                re += (md - ds) * (md - ds);
                rn += ds * ds;
            }
            e_d += re;
            n_d += rn;
            worst = std::max(worst, std::sqrt(re / std::max(rn, 1e-30)));
        }
    }
    std::printf("%s vs CPU max abs (relative to peak) gate/up %.6g (%.6g), down %.6g (%.6g)\n",
                f.name, gu_err, gu_err / gu_peak, d_err, d_err / d_peak);
    const double rg = std::sqrt(e_gu / n_gu), rd = std::sqrt(e_d / n_d);
    const bool ok = rg < 2e-2 && rd < 2e-2 && worst < 0.1;
    std::printf("%s %-28s against double: gate/up rel RMS %.2e, down rel RMS %.2e, worst row %.3f\n", ok ? "ok  " : "FAIL",
                f.name, rg, rd, worst);
    return bad + !ok;
}

// Compare the entire packed row, including padding and the partial sums used by asymmetric weights.
void packed_swiglu(int width, ggml_type type, cudaStream_t s, bool time) {
    constexpr int rows = 137, probe = 73;
    const int blocks = (int) mmq::q8_blocks(width);
    constexpr size_t bytes = 144;   // scale header and 128 signed codes
    std::mt19937 rng(81);
    std::vector<float> gu((size_t) rows * 2 * width);
    for (float& val : gu) val = (int(rng() % 4097) - 2048) / 512.0f;
    std::fill_n(gu.begin(), 2 * width, 0.0f);
    Dev input(gu.size() * sizeof(float)), h(gu.size() / 2 * sizeof(float)), packed(mmq::q8_bytes(rows, width));
    ck(cudaMemcpyAsync(input.p, gu.data(), gu.size() * sizeof(float), cudaMemcpyHostToDevice, s), "gate/up");
    const auto split = [&] {
        mmq::swiglu(input.as<float>(), h.as<float>(), rows, width, false, s);
        mmq::quantize(h.as<float>(), nullptr, packed.p, type, width, width, rows, s);
    };
    const auto fused = [&] { mmq::swiglu_quantize(input.as<float>(), packed.p, type, rows, width, s); };
    const auto read = [&](int count) {
        std::vector<uint8_t> result(bytes * blocks * count);
        ck(cudaStreamSynchronize(s), "pack");
        ck(cudaMemcpy(result.data(), packed.p, result.size(), cudaMemcpyDeviceToHost), "packed rows");
        return result;
    };
    split();
    const auto ref = read(rows);
    ck(cudaMemsetAsync(packed.p, 0xa5, ref.size(), s), "poison");
    fused();
    const auto got = read(rows);
    if (got != ref) throw std::runtime_error("SwiGLU pack differs from separate kernels");
    mmq::swiglu_quantize(input.as<float>() + probe * 2 * width, packed.p, type, 1, width, s);
    const auto alone = read(1);
    for (int j = 0; j < blocks; ++j)
        if (std::memcmp(alone.data() + bytes * j, got.data() + bytes * (j * rows + probe), bytes))
            throw std::runtime_error("SwiGLU pack depends on row position");

    // Compare unpacked codes to double SwiGLU in units of each scale group's peak.
    const int span = type == GGML_TYPE_Q2_K ? 64 : 32;
    double abs_max = 0, rel_max = 0;
    for (int r = 0; r < rows; ++r) {
        const float* x = gu.data() + r * 2 * width;
        for (int j = 0; j < width; j += span) {
            const uint8_t* block = got.data() + bytes * ((j / 128) * rows + r);
            const int lane = j % 128 / span;
            float scale;
            if (type == GGML_TYPE_IQ4_XS) {
                std::memcpy(&scale, block + lane * 4, 4);
            } else {
                ggml_fp16_t bits;
                std::memcpy(&bits, block + lane * (span == 64 ? 2 : 4), 2);
                scale = ggml_fp16_to_fp32(bits);
            }
            if (!std::isfinite(scale)) throw std::runtime_error("nonfinite packed scale");
            double peak = 0, error = 0;
            for (int i = j; i < j + span; ++i) {
                const double val = x[i] / (1.0 + std::exp(-double(x[i]))) * x[width + i];
                const int8_t code = (int8_t) block[16 + i % 128];
                error = std::max(error, std::abs(val - code * double(scale)));
                peak = std::max(peak, std::abs(val));
            }
            abs_max = std::max(abs_max, error);
            rel_max = std::max(rel_max, error / std::max(peak, 1e-30));
        }
    }
    if (rel_max > 0.0045) throw std::runtime_error("packed SwiGLU exceeds rounding tolerance");
    std::printf("ok   SwiGLU %d %s bitwise, double max abs %.6g, max relative to group peak %.6g\n",
                width, ggml_type_name(type), abs_max, rel_max);
    if (!time) return;
    cudaEvent_t start, end;
    ck(cudaEventCreate(&start), "start");
    ck(cudaEventCreate(&end), "end");
    const auto measure = [&](auto call) {
        constexpr int iters = 2000;
        for (int i = 0; i < 100; ++i) call();
        ck(cudaEventRecord(start, s), "start");
        for (int i = 0; i < iters; ++i) call();
        ck(cudaEventRecord(end, s), "end");
        ck(cudaEventSynchronize(end), "sync");
        float ms;
        ck(cudaEventElapsedTime(&ms, start, end), "elapsed");
        return ms * 1000 / iters;
    };
    const double before = measure(split), after = measure(fused);
    const double kb = (gu.size() * sizeof(float) + got.size()) / 1000.0;
    std::printf("bench SwiGLU %d x %d %s split %.3f us (%.1f GB/s), fused %.3f us (%.1f GB/s)\n",
                rows, width, ggml_type_name(type), before, kb / before, after, kb / after);
    cudaEventDestroy(start);
    cudaEventDestroy(end);
}

void bench(const Fmt& f0, cudaStream_t s, int T = 16384) {
    Fmt f = f0;
    f.layout();
    const int E = Q4::kA3b.n_expert;
    const int64_t R = (int64_t) T * K, per = R / E;
    std::vector<int32_t> bounds((size_t) E + 1);
    for (int e = 0; e <= E; ++e) bounds[(size_t) e] = (int32_t) (e * per);
    Group g(f, E, R);
    std::mt19937 rng(3);
    std::vector<uint8_t> b = make_blob(f, rng);
    for (int e = 0; e < E; ++e) {   // distinct blobs: each read once per tile, as the engine's
        g.blob.push_back(new Dev(f.bytes));
        put(g.blob.back()->p, b.data(), f.bytes, "blob");
    }
    upload_bounds(g, bounds);
    ck(cudaMemset(g.xq.p, 0, mmq::q8_bytes(R, N)), "xq");
    mmq::Context ctx;
    cudaEvent_t a, z;
    ck(cudaEventCreate(&a), "event");
    ck(cudaEventCreate(&z), "event");
    if (T < 2048) {
        // Time the expert products with the group bounds already available on both paths.
        mmq::Resident table{};
        for (int e = 0; e < E; ++e) table.blob[e] = g.blob[e]->as<uint8_t>();
        std::vector<int32_t> picks(R);
        for (int i = 0; i < R; ++i) picks[i] = i % E;
        Dev ids(R * 4), slots(R * 4), src(R * 4);
        put(ids.p, picks.data(), R * 4, "ids");
        qwada::prefill::fused::group(ids.as<int32_t>(), R, K, E, g.h.p, slots.as<int32_t>(), src.as<int32_t>(),
                                     s, nullptr, &table);
        for (bool resident : {false, true}) {
            const auto call = [&] {
                if (resident)
                    mmq::resident_products(table, E, (int) R, N, FF, f.down_off, g.xq.p, g.gu.as<float>(),
                                           g.hq.p, g.d.as<float>(), s);
                else
                    layer(g, bounds, s, ctx, [](int) { return true; }, true, true);
            };
            for (int i = 0; i < 4; ++i) call();
            ck(cudaEventRecord(a, s), "start");
            for (int i = 0; i < 40; ++i) call();
            ck(cudaEventRecord(z, s), "stop");
            ck(cudaEventSynchronize(z), "sync");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, a, z), "time");
            const double us = ms * 1000 / 40;
            std::printf("bench IQ4_XS/Q4_K %d tokens, %s MMQ %.2f us/layer (%.2f TFLOP/s)\n", T,
                        resident ? "resident" : "grouped", us, 6.0 * N * FF * R / us / 1e6);
        }
        cudaEventDestroy(a);
        cudaEventDestroy(z);
        return;
    }
    const auto time = [&](auto in_place, bool gather) {
        float best = 1e30f;
        for (int rep = 0; rep < 6; ++rep) {
            ck(cudaEventRecord(a, s), "record");
            layer(g, bounds, s, ctx, in_place, gather);
            ck(cudaEventRecord(z, s), "record");
            ck(cudaEventSynchronize(z), "sync");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, a, z), "elapsed");
            if (rep > 0) best = std::min(best, ms);
        }
        return best;
    };
    const float gathered = time([](int) { return false; }, true);
    const float products = time([](int) { return false; }, false);
    const float in_place = time([](int) { return true; }, true);
    std::printf("bench %-28s one layer, %d tokens x top %d over %d experts: gathered %.2f ms (products alone %.2f), "
                "in place %.2f ms (%.1f%% less)\n",
                f.name, T, K, E, gathered, products, in_place, 100.0 * (gathered - in_place) / gathered);
    cudaEventDestroy(a);
    cudaEventDestroy(z);
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--exclusive-cuda") == 0 && !qwada::test::claim_cuda()) return 1;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    bool do_bench = true;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--no-bench") == 0) do_bench = false;
    try {
        int bad = 0;
        const auto expect = [&](bool v, const char* what) {
            std::printf("%s %s\n", v ? "ok  " : "FAIL", what);
            bad += !v;
        };
        expect(mmq::exact_width(GGML_TYPE_IQ4_XS, N) && mmq::exact_width(GGML_TYPE_Q4_K, FF) &&
                   mmq::exact_width(GGML_TYPE_IQ4_XS, Q4::kFlash.embd),
               "exact_width: whole 256-value tiles");
        expect(!mmq::exact_width(GGML_TYPE_IQ4_NL, Q4::kFlash.ff) && !mmq::exact_width(GGML_TYPE_Q5_0, Q4::kFlash.ff),
               "exact_width: 640 values of a 32-value block type read past the row");
        const Fmt fmts[] = {{GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, "IQ4_XS / Q4_K"},
                            {GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, "IQ3_S + IQ4_XS up / Q4_K"}};
        cudaStream_t s;
        ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
        for (int width : {Q4::kA3b.ff, Q4::kFlash.ff})
            for (auto type : {GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, GGML_TYPE_Q2_K})
                packed_swiglu(width, type, s, do_bench);
        for (const Fmt& f : fmts) bad += parity(f, s);
        if (do_bench) for (int tokens : {256, 512, 1024, 1536, 16384}) bench(fmts[0], s, tokens);
        cudaStreamDestroy(s);
        return bad ? 1 : 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "prefill_mmq_in_place_test: %s\n", ex.what());
        return 1;
    }
}
