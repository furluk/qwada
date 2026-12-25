// The draft kernels over the blocks of several conversations: the wide projections and hyper-connection read against a
// CPU reference and themselves at fewer rows, and every block-aware kernel against one block at a time.
#include "../../../exclusive_cuda.hpp"
#include "dflash2_reference.hpp"
#include "qwada/ggml/ggml.h"
#include "qwada/kernels/bf16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <random>
#include <string>
#include <vector>

using namespace qwada::core::dflash2;
using qwada::kernels::bf16_from_f32;
using qwada::kernels::f32_from_bf16;

namespace {

bool ok = true;
std::mt19937 rng(816);

void check(cudaError_t error) {
    if (error == cudaSuccess) return;
    std::printf("CUDA: %s\n", cudaGetErrorString(error));
    std::exit(2);
}

template <class T> struct Buffer {
    T* gpu = nullptr;
    std::vector<T> cpu;
    explicit Buffer(size_t n) : cpu(n) {
        check(cudaMalloc((void**) &gpu, n * sizeof(T)));
        check(cudaMemset(gpu, 0, n * sizeof(T)));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(gpu); }
    void upload() { check(cudaMemcpy(gpu, cpu.data(), cpu.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    const std::vector<T>& download() {
        check(cudaDeviceSynchronize());
        check(cudaMemcpy(cpu.data(), gpu, cpu.size() * sizeof(T), cudaMemcpyDeviceToHost));
        return cpu;
    }
};
using BF = Buffer<uint16_t>;

float uniform(float limit) { return limit * (float(rng() % 65537) - 32768.0f) / 32768.0f; }
void fill(BF& b, float limit = 0.8f) {
    for (auto& x : b.cpu) x = bf16_from_f32(uniform(limit));
    b.upload();
}
void fill(Buffer<float>& b, float limit, float centre = 0.0f) {
    for (auto& x : b.cpu) x = centre + uniform(limit);
    b.upload();
}

void expect(bool good, const std::string& what) {
    if (!good) std::printf("FAILED: %s\n", what.c_str());
    ok &= good;
}

void measure(const std::string& label, size_t bytes, const std::function<void()>& launch) {
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    constexpr int repeats = 50;
    for (int i = 0; i < repeats; ++i) launch();
    check(cudaEventRecord(start));
    for (int i = 0; i < repeats; ++i) launch();
    check(cudaEventRecord(end));
    check(cudaEventSynchronize(end));
    float ms;
    check(cudaEventElapsedTime(&ms, start, end));
    std::printf("%s: %.2f us, %.2f effective GB/s\n", label.c_str(), 1000.0 * ms / repeats, bytes * repeats / (ms * 1e6));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
}

struct Error {
    double square = 0, signal = 0, abs = 0;
    void add(double got, double want) {
        square += (got - want) * (got - want);
        signal += want * want;
        abs = std::max(abs, std::abs(got - want));
    }
    void report(const std::string& what, double limit) const {
        const double nrms = std::sqrt(square / signal);
        std::printf("%s against CPU: NRMS %.3g, max abs %.3g\n", what.c_str(), nrms, abs);
        expect(std::isfinite(nrms) && nrms <= limit, what);
    }
};

// A quantized matrix of random blocks with sane scales, and its dequantized rows.
struct Matrix {
    ggml_type type;
    int in;
    size_t row_bytes;
    Buffer<uint8_t> w;
    Matrix(ggml_type type_, int rows, int in_) : type(type_), in(in_), row_bytes(ggml_row_size(type_, in_)), w(row_bytes * rows) {
        for (auto& b : w.cpu) b = (uint8_t) rng();
        const size_t block = ggml_row_size(type, 256);
        for (size_t i = 0; i < w.cpu.size(); i += block) {
            const uint16_t scale[] = {ggml_fp32_to_fp16((1 + rng() % 64) / 65536.f), ggml_fp32_to_fp16((1 + rng() % 64) / 8192.f)};
            if (type == GGML_TYPE_Q4_K) std::memcpy(w.cpu.data() + i, scale, 4);
            else std::memcpy(w.cpu.data() + i + block - 2, scale, 2);
        }
        w.upload();
    }
    std::vector<float> row(int r) const {
        std::vector<float> out(in);
        ggml_get_type_traits(type)->to_float(w.cpu.data() + r * row_bytes, out.data(), in);
        return out;
    }
};
double dot(const std::vector<float>& w, const BF& x, int r) {
    double sum = 0;
    for (size_t i = 0; i < w.size(); ++i) sum += double(w[i]) * f32_from_bf16(x.cpu[r * w.size() + i]);
    return sum;
}

// A row's result must not depend on how many others are computed with it: a conversation then drafts the same alone.
template <class T>
void row_counts(const std::string& what, Buffer<T>& y, int stride, const std::function<void(int)>& run) {
    run(wide_rows);
    const auto full = y.download();
    for (int rows : {1, 3, 8, 9, 16, 21, 24, 31}) {
        check(cudaMemset(y.gpu, 0x5a, y.cpu.size() * sizeof(T)));
        run(rows);
        const auto& got = y.download();
        const size_t n = (size_t) rows * stride;
        expect(std::memcmp(got.data(), full.data(), n * sizeof(T)) == 0, what + " with " + std::to_string(rows) + " rows");
        const auto* rest = reinterpret_cast<const uint8_t*>(got.data() + n);
        expect(std::all_of(rest, rest + (got.size() - n) * sizeof(T), [](uint8_t b) { return b == 0x5a; }), what + " bounds");
    }
    run(wide_rows);
    y.download();
}

void projection(int out, int in) {
    const auto name = "wide Q4_K projection " + std::to_string(out) + " x " + std::to_string(in);
    Matrix w(GGML_TYPE_Q4_K, out, in);
    BF x((size_t) wide_rows * in), y((size_t) wide_rows * out);
    fill(x);
    row_counts<uint16_t>(name, y, out, [&](int rows) { project_wide_q4(w.w.gpu, x.gpu, y.gpu, rows, out, in, nullptr); });
    Error e;
    for (int j = 0; j < out; j += j < 17 ? 1 : 37) {
        const auto row = w.row(j);
        for (int r = 0; r < wide_rows; r += 3) e.add(f32_from_bf16(y.cpu[(size_t) r * out + j]), dot(row, x, r));
    }
    e.report(name, 0.004);
    for (int rows : {8, wide_rows})
        measure(name + ", " + std::to_string(rows) + " rows", w.w.cpu.size() + 2ull * rows * (in + out),
                [&] { project_wide_q4(w.w.gpu, x.gpu, y.gpu, rows, out, in, nullptr); });
}

void swiglu_projection(int width, int in) {
    const auto name = "wide Q4_K SwiGLU " + std::to_string(width) + " x " + std::to_string(in);
    Matrix w(GGML_TYPE_Q4_K, 2 * width, in);
    BF x((size_t) wide_rows * in), y((size_t) wide_rows * width);
    fill(x);
    row_counts<uint16_t>(name, y, width, [&](int rows) { swiglu_wide_q4(w.w.gpu, x.gpu, y.gpu, rows, width, in, nullptr); });
    Error e;
    for (int j = 0; j < width; j += j < 17 ? 1 : 37) {
        const auto gate = w.row(j), up = w.row(width + j);
        for (int r = 0; r < wide_rows; r += 3) {
            const double g = dot(gate, x, r);
            e.add(f32_from_bf16(y.cpu[(size_t) r * width + j]), g / (1 + std::exp(-g)) * dot(up, x, r));
        }
    }
    e.report(name, 0.005);
    for (int rows : {8, wide_rows})
        measure(name + ", " + std::to_string(rows) + " rows", w.w.cpu.size() + 2ull * rows * (in + width),
                [&] { swiglu_wide_q4(w.w.gpu, x.gpu, y.gpu, rows, width, in, nullptr); });
}

void head(int in) {
    constexpr int rows = 6000, scored = 5003, stride = scored + 13;
    const auto name = "wide Q6_K head " + std::to_string(in);
    Matrix w(GGML_TYPE_Q6_K, rows, in);
    BF x((size_t) wide_rows * in);
    Buffer<float> y((size_t) wide_rows * stride);
    Buffer<int32_t> map(scored);
    fill(x);
    for (int i = 0; i < scored; ++i) map.cpu[i] = i % 97 == 5 ? -1 : (int32_t) (rng() % rows);
    map.upload();
    auto run = [&](int n) { head_wide_q6(w.w.gpu, map.gpu, x.gpu, y.gpu, n, scored, in, stride, nullptr); };
    check(cudaMemset(y.gpu, 0x5a, y.cpu.size() * sizeof(float)));
    run(wide_rows);
    const auto full = y.download();
    Error e;
    for (int j = 0; j < scored; ++j) {
        const auto row = map.cpu[j] < 0 ? std::vector<float>{} : w.row(map.cpu[j]);
        for (int r = 0; r < wide_rows; r += j % 8 ? 31 : 5) {
            const float got = full[(size_t) r * stride + j];
            if (row.empty()) expect(got == -INFINITY, name + " unused row");
            else e.add(got, dot(row, x, r));
        }
    }
    e.report(name, 0.003);
    for (int n : {1, 7, 12, 20, 28}) {
        check(cudaMemset(y.gpu, 0x5a, y.cpu.size() * sizeof(float)));
        run(n);
        const auto& got = y.download();
        bool same = true;
        for (int r = 0; r < wide_rows; ++r)
            for (int j = 0; j < stride; ++j) {
                uint32_t bits;
                std::memcpy(&bits, &got[(size_t) r * stride + j], 4);
                same &= r < n && j < scored ? got[(size_t) r * stride + j] == full[(size_t) r * stride + j] : bits == 0x5a5a5a5au;
            }
        expect(same, name + " with " + std::to_string(n) + " rows");
    }
    for (int n : {7, 28})
        measure(name + ", " + std::to_string(n) + " rows", scored * w.row_bytes, [&] { run(n); });
}

void connection_read() {
    constexpr int blocks = 4, all = blocks * B, D = hc * H;
    BF weights((size_t) (rank + 8) * D), up((size_t) D * rank), xn((size_t) all * D), low(all * rank), out(all * H);
    Buffer<float> weight(D), start((size_t) all * D), stack((size_t) all * D), written(all * H), previous(all * hc), inject(all * hc);
    fill(weights, 0.04f);
    std::fill(weights.cpu.begin() + (size_t) (rank + hc) * D, weights.cpu.end(), (uint16_t) 0);
    weights.upload();
    fill(up, 0.1f);
    fill(weight, 0.2f, 1.0f);
    fill(start, 2.0f);
    fill(written, 1.0f);
    fill(previous, 4.0f);
    auto run = [&](int first, int rows, int n, bool write, bool injection) {
        hc_read_wide({stack.gpu, written.gpu, write ? previous.gpu : nullptr, weight.gpu, weights.gpu, up.gpu,
                      injection ? inject.gpu : nullptr, xn.gpu, low.gpu, out.gpu, first, rows}, n, nullptr);
    };
    auto reset = [&] { check(cudaMemcpy(stack.gpu, start.gpu, start.cpu.size() * sizeof(float), cudaMemcpyDeviceToDevice)); };
    auto sigmoid = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
    std::vector<float> down_f(weights.cpu.size()), up_f(up.cpu.size());
    std::transform(weights.cpu.begin(), weights.cpu.end(), down_f.begin(), f32_from_bf16);
    std::transform(up.cpu.begin(), up.cpu.end(), up_f.begin(), f32_from_bf16);
    for (const bool write : {false, true}) {
        reset();
        run(0, B, blocks, write, true);
        const auto mixed = out.download();
        const auto injected = inject.download();
        const auto after = stack.download();
        Error read, connection, residual;
        for (int r = 0; r < all; r += 5) {
            std::vector<double> x(D), small(rank);
            for (int c = 0; c < hc; ++c) {
                const double gain = write ? 2 * sigmoid(previous.cpu[r * hc + c] / hc) : 0;
                double square = 0;
                for (int j = 0; j < H; ++j) {
                    const double v = start.cpu[(size_t) r * D + c * H + j] + gain * written.cpu[r * H + j];
                    residual.add(after[(size_t) r * D + c * H + j], v);
                    square += v * v;
                    x[c * H + j] = v * weight.cpu[c * H + j];
                }
                for (int j = 0; j < H; ++j) x[c * H + j] /= std::sqrt(square / H + 1e-6);
            }
            auto times = [&](int row) {
                double sum = 0;
                for (int i = 0; i < D; ++i) sum += down_f[(size_t) row * D + i] * x[i];
                return sum;
            };
            for (int c = 0; c < hc; ++c) connection.add(injected[r * hc + c], times(rank + c));
            for (int i = 0; i < rank; ++i) {
                const double v = times(i) / hc;
                small[i] = v * sigmoid(v);
            }
            for (int j = 0; j < H; ++j) {
                double sum = 0;
                for (int c = 0; c < hc; ++c) {
                    double gate = 0;
                    for (int i = 0; i < rank; ++i) gate += up_f[(size_t) (c * H + j) * rank + i] * small[i];
                    sum += x[c * H + j] * sigmoid(gate);
                }
                read.add(f32_from_bf16(mixed[r * H + j]), sum / hc);
            }
        }
        const std::string name = write ? "wide connection read after a write" : "wide connection read";
        read.report(name, 0.005);
        connection.report(name + ", injection", 0.005);
        residual.report(name + ", residual", 1e-6);
        for (int n = 1; n < blocks; ++n) {
            reset();
            run(0, B, n, write, true);
            expect(std::equal(mixed.begin(), mixed.begin() + n * B * H, out.download().begin()), name + " of fewer blocks");
            expect(std::equal(injected.begin(), injected.begin() + n * B * hc, inject.download().begin()), name + " of fewer blocks");
        }
        // the final read: the scored rows only, packed
        reset();
        run(1, 5, blocks, write, false);
        out.download();
        for (int i = 0; i < blocks * 5; ++i)
            expect(std::equal(out.cpu.begin() + i * H, out.cpu.begin() + (i + 1) * H, mixed.begin() + (i / 5 * B + 1 + i % 5) * H),
                   name + " of some rows");
    }
    for (int n : {1, blocks})
        measure("wide connection read, " + std::to_string(n) + " blocks", 2ull * (2 * rank + hc) * D + 8ull * n * B * D,
                [&] { run(0, B, n, true, true); });
}

// f(blocks, first block) into `outputs`; all blocks at once against each alone.
void one_at_a_time(const std::string& what, int blocks, std::initializer_list<BF*> outputs, const std::function<void(int, int)>& f) {
    f(blocks, 0);
    std::vector<std::vector<uint16_t>> together;
    for (BF* b : outputs) {
        together.push_back(b->download());
        check(cudaMemset(b->gpu, 0, b->cpu.size() * 2));
    }
    for (int i = 0; i < blocks; ++i) f(1, i);
    size_t at = 0;
    bool same = true;
    for (BF* b : outputs) same &= b->download() == together[at++];
    expect(same, what);
    std::printf("%s, %d blocks: %s\n", what.c_str(), blocks, same ? "equal to one at a time" : "different");
}

void block_kernels(bool flash_next) {
    const Shape shape = flash_next ? flash : a3b;
    const std::string tag = flash_next ? "Flash-Next " : "";
    const int h = shape.width, q = shape.q_width(), keys = shape.kv_width(), row = q + 2 * keys;
    for (const int per : {B, 4}) {
        if (flash_next && per != B) continue;   // its attention always takes the whole block
        constexpr int blocks = 3;
        const int all = blocks * per;
        BF x(all * h), weight(h), scored(blocks * (per - 1) * h), delta(all * shape.coeffs()), base(4 * h), y(all * h);
        BF residual(all * h), seed(all * h);
        fill(x); fill(weight); fill(delta); fill(base); fill(seed);
        one_at_a_time(tag + "norm of the scored rows", blocks, {&scored}, [&](int n, int b) {
            norm(x.gpu + b * per * h, weight.gpu, scored.gpu + b * (per - 1) * h, n * (per - 1), nullptr, false, h, per - 1);
        });
        one_at_a_time(tag + "convolution", blocks, {&y}, [&](int n, int b) {
            conv(x.gpu + b * per * h, delta.gpu + b * per * shape.coeffs(), base.gpu, y.gpu + b * per * h, n * per, false, nullptr,
                 nullptr, h, per);
        });
        one_at_a_time(tag + "convolution into the residual", blocks, {&residual}, [&](int n, int b) {
            check(cudaMemcpy(residual.gpu + b * per * h, seed.gpu + b * per * h, (size_t) n * per * h * 2, cudaMemcpyDeviceToDevice));
            conv(x.gpu + b * per * h, delta.gpu + b * per * shape.coeffs(), base.gpu, nullptr, n * per, true,
                 residual.gpu + b * per * h, nullptr, h, per);
        });
        BF projected(all * row), qn(dim), kn(dim), qs(all * q), ks(all * keys), vs(all * keys), answer(all * q);
        BF ck(blocks * W * keys), cv(blocks * W * keys);
        Buffer<int64_t> pos(blocks);
        pos.cpu = {5, 300, 3 * W + 11};
        pos.upload();
        fill(projected); fill(qn); fill(kn); fill(ck); fill(cv);
        one_at_a_time(tag + "queries and keys", blocks, {&qs, &ks, &vs}, [&](int n, int b) {
            qkv_dev(projected.gpu + b * per * row, qn.gpu, kn.gpu, qs.gpu + b * per * q, ks.gpu + b * per * keys,
                    vs.gpu + b * per * keys, n * per, pos.gpu + b, nullptr, flash_next, per);
        });
        const size_t scratch = attention_workspace(dim, W) * shape.queries / heads;
        Buffer<float> partial(blocks * scratch);
        Buffer<BlockContext> table(blocks);
        for (int b = 0; b < blocks; ++b) {
            table.cpu[b] = {};
            table.cpu[b].k[2] = ck.gpu + b * W * keys;
            table.cpu[b].v[2] = cv.gpu + b * W * keys;
            table.cpu[b].partial = partial.gpu + b * scratch;
        }
        table.upload();
        one_at_a_time(tag + "attention", blocks, {&answer}, [&](int n, int b) {
            if (n > 1) {
                attention_mma(qs.gpu, ks.gpu, vs.gpu, nullptr, nullptr, per, dim, pos.gpu, W, false, nullptr, answer.gpu, nullptr,
                              flash_next, table.gpu, 2, n);
                return;
            }
            attention_mma(qs.gpu + b * per * q, ks.gpu + b * per * keys, vs.gpu + b * per * keys, ck.gpu + b * W * keys,
                          cv.gpu + b * W * keys, per, dim, pos.gpu + b, W, false, partial.gpu, answer.gpu + b * per * q, nullptr,
                          flash_next);
        });
    }
}

void dmtp_blocks() {
    constexpr int blocks = 3, all = blocks * B, row = dmtp_q + 2 * dmtp_kv, cells = 4096;
    BF projected(all * row), qn(dmtp_dim), kn(dmtp_dim), qs(all * dmtp_q), ks(all * dmtp_kv), vs(all * dmtp_kv), gate(all * dmtp_q);
    BF answer(all * dmtp_q), ck((size_t) blocks * cells * dmtp_kv), cv((size_t) blocks * cells * dmtp_kv);
    BF embedding(all * H), delta(blocks * H);
    Buffer<int64_t> pos(blocks);
    pos.cpu = {7, 700, cells - B};
    pos.upload();
    fill(projected); fill(qn); fill(kn); fill(gate); fill(ck); fill(cv); fill(embedding); fill(delta);
    one_at_a_time("DMTP queries and keys", blocks, {&qs, &ks, &vs}, [&](int n, int b) {
        dmtp_qkv(projected.gpu + b * B * row, qn.gpu, kn.gpu, qs.gpu + b * B * dmtp_q, ks.gpu + b * B * dmtp_kv,
                 vs.gpu + b * B * dmtp_kv, pos.gpu + b, nullptr, n);
    });
    // the last layer attends to the whole context, of a length of its own per conversation
    const int capacity[blocks] = {512, 1024, cells};
    const size_t scratch = attention_workspace(dmtp_dim, cells);
    Buffer<float> partial(blocks * scratch);
    Buffer<BlockContext> table(blocks);
    for (int b = 0; b < blocks; ++b) {
        table.cpu[b] = {};
        table.cpu[b].k[1] = ck.gpu + (size_t) b * cells * dmtp_kv;
        table.cpu[b].v[1] = cv.gpu + (size_t) b * cells * dmtp_kv;
        table.cpu[b].partial = partial.gpu + b * scratch;
        table.cpu[b].tiles = attention_tiles(capacity[b]);
    }
    table.upload();
    for (const bool full : {false, true})
        one_at_a_time(full ? "DMTP attention over the context" : "DMTP attention over the window", blocks, {&answer}, [&](int n, int b) {
            if (n > 1) {
                attention_mma(qs.gpu, ks.gpu, vs.gpu, nullptr, nullptr, B, dmtp_dim, pos.gpu, cells, full, nullptr, answer.gpu, nullptr,
                              false, table.gpu, 1, n);
                return;
            }
            attention_mma(qs.gpu + b * B * dmtp_q, ks.gpu + b * B * dmtp_kv, vs.gpu + b * B * dmtp_kv, table.cpu[b].k[1],
                          table.cpu[b].v[1], B, dmtp_dim, pos.gpu + b, capacity[b], full, partial.gpu, answer.gpu + b * B * dmtp_q,
                          nullptr);
        });
    Buffer<float> stack((size_t) all * hc * H);
    dmtp_condition_stack(embedding.gpu, delta.gpu, stack.gpu, nullptr, blocks);
    const auto together = stack.download();
    for (int b = 0; b < blocks; ++b)
        dmtp_condition_stack(embedding.gpu + b * B * H, delta.gpu + b * H, stack.gpu + (size_t) b * B * hc * H, nullptr);
    expect(stack.download() == together, "DMTP condition");
    dmtp_gate(answer.gpu, gate.gpu, nullptr, blocks);
    BF expected(answer.cpu.size());
    for (size_t i = 0; i < answer.cpu.size(); ++i) {   // `answer.cpu` holds the values before the gate
        const float g = f32_from_bf16(bf16_from_f32(1 / (1 + std::exp(-f32_from_bf16(gate.cpu[i])))));
        expected.cpu[i] = bf16_from_f32(f32_from_bf16(answer.cpu[i]) * g);
    }
    answer.download();
    Error e;
    for (size_t i = 0; i < answer.cpu.size(); i += 7) e.add(f32_from_bf16(answer.cpu[i]), f32_from_bf16(expected.cpu[i]));
    e.report("DMTP gate", 0.002);

    Buffer<float> heads_in(blocks * H);
    BF heads_out(blocks * H);
    fill(heads_in, 1.0f);
    for (int b = 0; b < blocks; ++b) table.cpu[b].first_head = heads_in.gpu + (blocks - 1 - b) * H;
    table.upload();
    first_heads(table.gpu, heads_out.gpu, blocks, nullptr);
    heads_out.download();
    bool same = true;
    for (int b = 0; b < blocks; ++b)
        for (int i = 0; i < H; ++i) same &= heads_out.cpu[b * H + i] == bf16_from_f32(heads_in.cpu[(blocks - 1 - b) * H + i]);
    expect(same, "first head inputs");
}

// Rows of one window into the rings of several conversations, against each conversation's own append.
void rings(bool dmtp, bool flash_next) {
    constexpr int slots = 3, window_rows = 13, cells = std::max(W, 1024);
    const int keys = dmtp ? dmtp_kv : flash_next ? flash.kv_width() : kv;
    const int capacity = dmtp ? cells : W;
    BF x(window_rows * 2 * keys), weight(dmtp ? dmtp_dim : dim);
    BF k((size_t) slots * cells * keys), v((size_t) slots * cells * keys);
    fill(x); fill(weight);
    struct { int first, rows; int64_t pos; } kept[slots] = {{0, 4, 9}, {5, 1, 3 * W - 1}, {7, 6, W - 3}};
    StoreRows at{};
    at.rows = window_rows;
    at.layer = taps - 1;
    at.norm[at.layer] = weight.gpu;
    for (int s = 0; s < slots; ++s) {
        if (dmtp) kept[s].pos %= cells - B;
        at.ring[s].k[at.layer] = k.gpu + (size_t) s * cells * keys;
        at.ring[s].v[at.layer] = v.gpu + (size_t) s * cells * keys;
        at.ring[s].capacity = capacity;
        for (int r = 0; r < kept[s].rows; ++r) at.row[at.n++] = {kept[s].first + r, s, kept[s].pos + r};
    }
    const std::string name = dmtp ? "DMTP context rows" : flash_next ? "Flash-Next context rows" : "context rows";
    one_at_a_time(name, slots, {&k, &v}, [&](int n, int s) {
        if (n > 1) {
            store_rows(at, x.gpu, 1, dmtp, flash_next, nullptr);
            return;
        }
        const auto& own = kept[s];
        const uint16_t* src = x.gpu + own.first * 2 * keys;
        uint16_t *dk = k.gpu + (size_t) s * cells * keys, *dv = v.gpu + (size_t) s * cells * keys;
        if (dmtp) dmtp_context_kv(src, weight.gpu, dk, dv, own.rows, own.pos, capacity, nullptr);
        else store_kv(src, weight.gpu, dk, dv, own.rows, own.pos, flash_next, nullptr);
    });
}

void selector() {
    constexpr int blocks = 3, count = 5, stride = 700, tokens = 900;
    BF rows(blocks * count * rank), pred(tokens * rank), succ(tokens * rank);
    Buffer<float> logits(blocks * count * stride), conf(blocks * count);
    Buffer<int> ids(blocks * count * top_k), out(blocks * count);
    Buffer<int32_t> maps(blocks * stride), anchors(blocks * 2);
    fill(rows); fill(pred); fill(succ);
    fill(logits, 1.0f);
    for (auto& m : maps.cpu) m = (int32_t) (rng() % tokens);
    for (auto& a : anchors.cpu) a = (int32_t) (rng() % tokens);
    for (size_t i = 0; i < ids.cpu.size(); ++i) ids.cpu[i] = (int) ((i * 37 + i / top_k * 5) % stride);
    maps.upload(); anchors.upload(); ids.upload();
    auto run = [&](int n, int b) {
        const int at = b * count;
        select_dev(logits.gpu + at * stride, ids.gpu + at * top_k, rows.gpu + at * rank, pred.gpu, succ.gpu, anchors.gpu + 2 * b, count,
                   out.gpu + at, conf.gpu + at, nullptr, maps.gpu + b * stride, stride, false, n, 2, stride);
    };
    run(blocks, 0);
    const auto picks = out.download();
    const auto shares = conf.download();
    for (int b = 0; b < blocks; ++b) run(1, b);
    expect(out.download() == picks && conf.download() == shares, "selector");

    // each conversation's own ids over the shared map
    Buffer<int32_t> own(blocks * tokens), shared(blocks * tokens);
    Buffer<BlockContext> table(blocks);
    for (auto& i : own.cpu) i = (int32_t) rng();
    own.upload();
    for (int b = 0; b < blocks; ++b) {
        table.cpu[b] = {};
        table.cpu[b].draft_rows = own.gpu + b * tokens;
    }
    table.upload();
    context_ids(table.gpu, shared.gpu, tokens, 100, blocks, nullptr);
    shared.download();
    bool same = true;
    for (int b = 0; b < blocks; ++b)
        for (int i = 0; i < tokens; ++i)
            same &= shared.cpu[b * tokens + i] == (i >= 100 && i < 100 + context_rows ? own.cpu[b * tokens + i] : 0);
    expect(same, "context ids");
}

void range_copy() {
    using qwada::kernels::CopyRange;
    constexpr size_t size = 1 << 20;
    Buffer<uint8_t> from(size), to(size);
    for (auto& b : from.cpu) b = (uint8_t) rng();
    from.upload();
    std::vector<uint8_t> expected(size, 0);
    CopyRange ranges[qwada::kernels::kCopyRanges];
    size_t src = 0, dst = 16;
    int n = 0;
    for (const size_t bytes : {16, 0, 4096, 16384, 16400, 49168, 304, 262144}) {
        ranges[n++] = {to.gpu + dst, from.gpu + src, (int64_t) bytes};
        std::copy_n(from.cpu.begin() + src, bytes, expected.begin() + dst);
        src += bytes + 48;
        dst += bytes + 16;
    }
    qwada::kernels::copy_ranges(ranges, n, nullptr);
    expect(to.download() == expected, "range copy");
    measure("range copy, 8 ranges", 2 * src, [&] { qwada::kernels::copy_ranges(ranges, n, nullptr); });
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--exclusive-cuda" && !qwada::test::claim_cuda()) return 1;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    projection(H, ff);
    projection(H, dmtp_ff);
    projection(dmtp_q + 2 * dmtp_kv, H);
    projection(H, taps * H);
    projection(flash.width, flash.intermediate);
    swiglu_projection(ff, H);
    swiglu_projection(dmtp_ff, H);
    swiglu_projection(flash.intermediate, flash.width);
    head(H);
    head(flash.width);
    connection_read();
    block_kernels(false);
    block_kernels(true);
    dmtp_blocks();
    rings(false, false);
    rings(false, true);
    rings(true, false);
    selector();
    range_copy();
    std::printf("%s\n", ok ? "all passed" : "FAILED");
    return ok ? 0 : 1;
}
