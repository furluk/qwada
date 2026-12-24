#include "../../../exclusive_cuda.hpp"
#include "dflash2_reference.hpp"
#include "qwada/ggml/ggml.h"
#include "qwada/kernels/bf16_bits.hpp"
#include "qwada/kernels/elementwise.hpp"
#include "qwada/kernels/native_mmvq.hpp"
#include "qwada/kernels/sampler.hpp"
#include "qwada/models/qwen4exp/kernels/fused_gr.hpp"
#include "qwada/models/qwen4exp/kernels/q6k_head.hpp"
#include "qwada/models/qwen4exp/shape.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace qwada::core::dflash2;
using qwada::kernels::bf16_from_f32;
using qwada::kernels::f32_from_bf16;

namespace {

void check(cudaError_t error) {
    if (error == cudaSuccess) return;
    std::printf("CUDA: %s\n", cudaGetErrorString(error));
    std::exit(2);
}

template <class T> struct Buffer {
    T* gpu = nullptr;
    std::vector<T> cpu;
    explicit Buffer(size_t n) : cpu(n) { check(cudaMalloc((void**) &gpu, n * sizeof(T))); }
    ~Buffer() { cudaFree(gpu); }
    void upload() { check(cudaMemcpy(gpu, cpu.data(), cpu.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    void download() { check(cudaMemcpy(cpu.data(), gpu, cpu.size() * sizeof(T), cudaMemcpyDeviceToHost)); }
};

template <class Launch>
void measure(const char* label, size_t bytes, const Launch& launch, cudaStream_t stream = nullptr, int calls = 1) {
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    launch();
    check(cudaEventRecord(start, stream));
    constexpr int repeats = 30;
    for (int i = 0; i < repeats; ++i) launch();
    check(cudaEventRecord(end, stream));
    check(cudaEventSynchronize(end));
    float ms;
    check(cudaEventElapsedTime(&ms, start, end));
    const double us = 1000.0 * ms / (repeats * calls);
    std::printf("%s: %.2f us, %.2f effective GB/s\n", label, us, bytes / (us * 1000));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
}

using BF = Buffer<uint16_t>;
using I64 = Buffer<int64_t>;
using I32 = Buffer<int32_t>;

struct Check {
    std::mt19937 rng{319};
    bool ok = true;

    void fill(BF& b) {
        std::uniform_real_distribution<float> rand(-0.8f, 0.8f);
        for (auto& x : b.cpu) x = bf16_from_f32(rand(rng));
        b.upload();
    }

    void compare(const char* label, BF& actual, const std::vector<double>& expected, double limit = 0.008) {
        actual.download();
        double abs = 0, rel = 0;
        for (size_t i = 0; i < expected.size(); ++i) {
            const double got = f32_from_bf16(actual.cpu[i]);
            const double error = std::fabs(got - expected[i]);
            abs = std::max(abs, error);
            rel = std::max(rel, error / std::max(1e-4, std::fabs(expected[i])));
            ok &= std::isfinite(got) && error <= limit;
        }
        std::printf("%s: max abs %.7g, max relative %.7g (floor 1e-4)\n", label, abs, rel);
    }
};

double value(const BF& b, size_t i) { return f32_from_bf16(b.cpu[i]); }
double round_bf(double x) { return f32_from_bf16(bf16_from_f32((float) x)); }

void pointwise(Check& c) {
    BF input(B * H), weight(H), result(B * H), delta(B * conv_coeffs), base(4 * H);
    c.fill(input); c.fill(weight); c.fill(delta); c.fill(base);
    std::vector<double> expected(B * H);

    Buffer<float> wide(B * H);
    BF features(B * H * taps);
    measure("BF16 to FP32", B * H * 6, [&] { widen(input.gpu, wide.gpu, B * H, nullptr); });
    qwada::kernels::f32_to_bf16_bulk(wide.gpu, result.gpu, B * H, nullptr);
    result.download();
    c.ok &= result.cpu == input.cpu;
    measure("feature capture", B * H * 6, [&] { capture(wide.gpu, features.gpu, B, 3, nullptr); });
    features.download();
    for (int i = 0; i < B * H; ++i) c.ok &= features.cpu[(i / H * taps + 3) * H + i % H] == input.cpu[i];

    measure("RMS norm", 2 * (2 * B + 1) * H, [&] { norm(input.gpu, weight.gpu, result.gpu, B, nullptr); });
    for (int row = 0; row < B; ++row) {
        double sum = 0;
        for (int i = 0; i < H; ++i) sum += std::pow(value(input, row * H + i), 2);
        for (int i = 0; i < H; ++i) expected[row * H + i] =
            value(input, row * H + i) * value(weight, i) / std::sqrt(sum / H + 1e-6);
    }
    c.compare("RMS norm", result, expected);
    const auto batched = result.cpu;
    for (int row = 0; row < B; ++row)
        norm(input.gpu + row * H, weight.gpu, result.gpu + row * H, 1, nullptr);
    result.download();
    c.ok &= result.cpu == batched;

    for (const bool post : {false, true}) {
        auto launch = [&](int rows) { conv(input.gpu, delta.gpu, base.gpu, result.gpu, rows, post, result.gpu, nullptr); };
        measure(post ? "convolution + residual" : "convolution", 2 * (2 * B * H + B * conv_coeffs + 2 * H),
                [&] { launch(B); });
        if (post) { result.cpu = input.cpu; result.upload(); }
        launch(B);
        for (int i = 0; i < B * H; ++i) {
            const int row = i / H, col = i % H;
            const int d = row * conv_coeffs + (post ? 2 * conv_groups : 0) + col / 16;
            const int k = (post ? 2 * H : 0) + col;
            double sum = (value(base, k) + value(delta, d)) * value(input, i);
            if (row > 0) sum += (value(base, k + H) + value(delta, d + conv_groups)) * value(input, i - H);
            expected[i] = post ? value(input, i) + round_bf(sum) : sum;
        }
        c.compare(post ? "convolution + residual" : "convolution", result, expected);
        const auto full = result.cpu;
        for (int rows = 2; rows < B; ++rows) {
            result.cpu = input.cpu;
            result.upload();
            launch(rows);
            result.download();
            c.ok &= std::equal(result.cpu.begin(), result.cpu.begin() + rows * H, full.begin());
            c.ok &= std::equal(result.cpu.begin() + rows * H, result.cpu.end(), input.cpu.begin() + rows * H);
        }
    }

    BF gate(B * 2 * ff), activated(B * ff);
    c.fill(gate);
    measure("SwiGLU", B * 3 * ff * 2, [&] { swiglu(gate.gpu, activated.gpu, B, nullptr); });
    expected.resize(B * ff);
    for (int i = 0; i < B * ff; ++i) {
        const int offset = (i / ff) * 2 * ff + i % ff;
        const double x = value(gate, offset);
        expected[i] = x * value(gate, offset + ff) / (1 + std::exp(-x));
    }
    c.compare("SwiGLU", activated, expected);
    const auto full = activated.cpu;
    for (int rows = 2; rows < B; ++rows) {
        activated.cpu.assign(B * ff, 0);
        activated.upload();
        swiglu(gate.gpu, activated.gpu, rows, nullptr);
        activated.download();
        c.ok &= std::equal(activated.cpu.begin(), activated.cpu.begin() + rows * ff, full.begin());
        c.ok &= std::all_of(activated.cpu.begin() + rows * ff, activated.cpu.end(), [](uint16_t x) { return x == 0; });
    }
}

void flash_capture(Check& c) {
    constexpr int width = flash.width;
    Buffer<float> residual(B * 4 * width);
    BF features(B * taps * width);
    for (size_t i = 0; i < residual.cpu.size(); ++i) residual.cpu[i] = float(int(i % 347) - 175) / 128;
    residual.upload();
    measure("Flash-Next residual mean", B * width * 18, [&] {
        capture_mean(residual.gpu, features.gpu, B, 0, nullptr);
    });
    for (int slot = 0; slot < taps; ++slot) capture_mean(residual.gpu, features.gpu, B, slot, nullptr);
    features.download();
    for (int r = 0; r < B; ++r) for (int i = 0; i < width; ++i) {
        float mean = 0;
        for (int j = 0; j < 4; ++j) mean += residual.cpu[(4 * r + j) * width + i] * 0.25f;
        for (int slot = 0; slot < taps; ++slot)
            c.ok &= features.cpu[(taps * r + slot) * width + i] == bf16_from_f32(mean);
    }
}

void rotary_attention(Check& c, bool flash_next) {
    const auto shape = flash_next ? flash : a3b;
    const int query_width = shape.q_width(), key_width = shape.kv_width(), num_heads = shape.queries, num_keys = shape.keys;
    BF src(B * (query_width + 2 * key_width)), q(B * query_width), k(B * key_width), v(B * key_width), wq(dim), wk(dim);
    BF ck(W * key_width), cv(W * key_width), answer(B * query_width);
    Buffer<float> partial(B * num_heads * tiles * (dim + 2));
    Buffer<float> mma_partial(attention_workspace(dim, W) * num_heads / a3b.queries);
    c.fill(src); c.fill(wq); c.fill(wk); c.fill(ck); c.fill(cv);
    for (const int pos : {0, 62, W + 193}) {
        I64 device_pos(1);
        device_pos.cpu[0] = pos;
        device_pos.upload();
        auto rotary = [&] { qkv(src.gpu, wq.gpu, wk.gpu, q.gpu, k.gpu, v.gpu, B, pos, nullptr); };
        auto rotary_dev = [&] { qkv_dev(src.gpu, wq.gpu, wk.gpu, q.gpu, k.gpu, v.gpu, B, device_pos.gpu, nullptr, flash_next); };
        auto attend = [&] { attention(q.gpu, k.gpu, v.gpu, ck.gpu, cv.gpu, pos, partial.gpu, answer.gpu, nullptr); };
        auto attend_dev = [&](int rows) { attention_dev(q.gpu, k.gpu, v.gpu, ck.gpu, cv.gpu, rows, device_pos.gpu,
                                                        partial.gpu, answer.gpu, nullptr); };
        auto attend_mma = [&](int rows) {
            attention_mma(q.gpu, k.gpu, v.gpu, ck.gpu, cv.gpu, rows, dim, device_pos.gpu, W, false,
                          mma_partial.gpu, answer.gpu, nullptr, flash_next);
        };
        if (pos > 0 && !flash_next) {
            measure("QKV RMS norm + RoPE", 4 * B * (query_width + 2 * key_width), rotary);
            measure("QKV RoPE, device pos", 4 * B * (query_width + 2 * key_width), rotary_dev);
        }
        if (flash_next) rotary_dev();
        else rotary();
        std::vector<double> query(B * query_width), keys(B * key_width), values(B * key_width), expected(B * query_width);
        for (int r = 0; r < B; ++r) {
            for (int h = 0; h < num_heads + num_keys; ++h) {
                const int offset = r * (query_width + 2 * key_width) + h * dim;
                const bool is_query = h < num_heads;
                const BF& weights = is_query ? wq : wk;
                auto* dst = is_query ? query.data() + r * query_width + h * dim : keys.data() + r * key_width + (h - num_heads) * dim;
                double sum = 0;
                for (int i = 0; i < dim; ++i) sum += std::pow(value(src, offset + i), 2);
                const double scale = 1 / std::sqrt(sum / dim + 1e-6);
                for (int i = 0; i < dim / 2; ++i) {
                    const int j = i + dim / 2;
                    const double theta = (pos + r) * std::pow(flash_next ? 1e4 : 1e7, -2.0 * i / dim);
                    const double a = round_bf(value(src, offset + i) * value(weights, i) * scale);
                    const double b = round_bf(value(src, offset + j) * value(weights, j) * scale);
                    dst[i] = a * std::cos(theta) - b * std::sin(theta);
                    dst[j] = b * std::cos(theta) + a * std::sin(theta);
                }
            }
            for (int i = 0; i < key_width; ++i) values[r * key_width + i] = value(src, r * (query_width + 2 * key_width) + query_width + key_width + i);
        }
        c.compare("query RMS norm + RoPE", q, query);
        c.compare("key RMS norm + RoPE", k, keys);
        c.compare("value copy", v, values, 0);
        rotary_dev();
        c.compare("query RMS norm + RoPE (device pos)", q, query);
        c.compare("key RMS norm + RoPE (device pos)", k, keys);
        c.compare("value copy (device pos)", v, values, 0);

        BF ctx_input(B * 2 * key_width), ctx_k(W * key_width), ctx_v(W * key_width);
        for (int r = 0; r < B; ++r)
            std::copy_n(src.cpu.data() + r * (query_width + 2 * key_width) + query_width, 2 * key_width, ctx_input.cpu.data() + r * 2 * key_width);
        ctx_input.upload();
        store_kv(ctx_input.gpu, wk.gpu, ctx_k.gpu, ctx_v.gpu, B, pos, flash_next, nullptr);
        ctx_k.download(); ctx_v.download();
        for (int r = 0; r < B; ++r) for (int i = 0; i < key_width; ++i) {
            const int slot = ((pos + r) % W) * key_width + i;
            c.ok &= ctx_k.cpu[slot] == k.cpu[r * key_width + i] && ctx_v.cpu[slot] == v.cpu[r * key_width + i];
        }

        if (pos > 0 && !flash_next) {
            measure("sliding attention", 4ull * W * key_width + 4 * B * query_width, attend);
            measure("sliding attention, eight rows", 4ull * W * key_width + 4 * B * query_width, [&] { attend_dev(B); });
            measure("sliding attention, four rows", 4ull * W * key_width + 4 * 4 * query_width, [&] { attend_dev(4); });
        }
        if (flash_next) measure("Flash-Next non-causal attention", 4ull * std::min(pos, W) * key_width +
                                4 * B * query_width, [&] { attend_mma(B); });
        else attend();
        for (int r = 0; r < B; ++r) for (int h = 0; h < num_heads; ++h) {
            const int output = r * query_width + h * dim;
            const int kh = h / (num_heads / num_keys);
            double sum = 0;
            for (int at = std::max(0, pos + r - W + 1); at <= pos + (flash_next ? B - 1 : r); ++at) {
                const int src_row = at < pos ? at % W : at - pos;
                const int offset = src_row * key_width + kh * dim;
                double dot = 0;
                for (int j = 0; j < dim; ++j)
                    dot += value(q, output + j) * value(at < pos ? ck : k, offset + j);
                const double p = std::exp(dot / std::sqrt((double) dim));
                sum += p;
                for (int j = 0; j < dim; ++j) expected[output + j] += p * value(at < pos ? cv : v, offset + j);
            }
            for (int j = 0; j < dim; ++j) expected[output + j] /= sum;
        }
        c.compare("sliding attention", answer, expected, 0.003);
        if (flash_next) continue;  // All eight draft rows attend to one another.
        const auto full = answer.cpu;
        attend_dev(B);
        c.compare("sliding attention (fixed tiles, device pos)", answer, expected, 0.003);
        c.ok &= answer.cpu == full;
        for (int rows = 2; rows < B; ++rows) {
            answer.cpu.assign(B * query_width, 0);
            answer.upload();
            attend_dev(rows);
            answer.download();
            c.ok &= std::equal(answer.cpu.begin(), answer.cpu.begin() + rows * query_width, full.begin());
            c.ok &= std::all_of(answer.cpu.begin() + rows * query_width, answer.cpu.end(), [](uint16_t x) { return x == 0; });
        }
        const size_t bytes = 4ull * std::min(pos, W) * key_width + 4 * B * query_width;
        measure("DFlash2 tensor attention, eight rows", bytes, [&] { attend_mma(B); });
        c.compare("DFlash2 tensor attention against CPU", answer, expected, 0.003);
        std::transform(full.begin(), full.end(), expected.begin(), f32_from_bf16);
        c.compare("DFlash2 tensor attention against original GPU", answer, expected, 0.003);
        const auto tensor = answer.cpu;
        for (int rows = 1; rows < B; ++rows) {
            attend_mma(rows);
            answer.download();
            c.ok &= std::equal(answer.cpu.begin(), answer.cpu.begin() + rows * query_width, tensor.begin());
        }
    }
}

void selector(Check& c, bool quantized) {
    constexpr int count = B - 1, anchor = top_k;
    BF input(count * rank), pred((top_k + 1) * rank), succ(top_k * rank);
    Buffer<float> logits(count * vocab);
    Buffer<int> candidates(count * top_k), out(count);
    Buffer<float> conf(count);
    c.fill(input); c.fill(pred); c.fill(succ);
    const auto* traits = ggml_get_type_traits(GGML_TYPE_Q4_K);
    const size_t stride = ggml_row_size(GGML_TYPE_Q4_K, rank);
    Buffer<uint8_t> pred_q4((top_k + 1) * stride), succ_q4(top_k * stride);
    auto table = [&](const BF& src, Buffer<uint8_t>& packed) {
        std::vector<float> values(src.cpu.size());
        std::transform(src.cpu.begin(), src.cpu.end(), values.begin(), f32_from_bf16);
        if (quantized) {
            traits->from_float_ref(values.data(), packed.cpu.data(), values.size());
            traits->to_float(packed.cpu.data(), values.data(), values.size());
            packed.upload();
        }
        return values;
    };
    auto prev_codes = table(pred, pred_q4), next_codes = table(succ, succ_q4);
    for (int row = 0; row < count; ++row) for (int j = 0; j < top_k; ++j) {
        logits.cpu[row * vocab + j] = j / 10.0f;
        candidates.cpu[row * top_k + j] = j;
    }
    logits.upload(); candidates.upload();
    I32 device_anchor(1);
    device_anchor.cpu[0] = anchor;
    device_anchor.upload();
    auto launch_dev = [&] {
        const void* p = quantized ? static_cast<void*>(pred_q4.gpu) : static_cast<void*>(pred.gpu);
        const void* q = quantized ? static_cast<void*>(succ_q4.gpu) : static_cast<void*>(succ.gpu);
        select_dev(logits.gpu, candidates.gpu, input.gpu, p, q, device_anchor.gpu, count, out.gpu,
                   conf.gpu, nullptr, nullptr, vocab, quantized);
    };
    if (quantized) measure("selector, Q4_K codebooks", count * (1 + top_k) * stride, launch_dev);
    else {
        auto launch = [&] { select(logits.gpu, candidates.gpu, input.gpu, pred.gpu, succ.gpu, anchor, count, out.gpu, nullptr); };
        measure("selector", 2 * count * (2 + top_k) * rank + 8 * count * top_k, launch);
        measure("selector, device anchor", 2 * count * (2 + top_k) * rank + 8 * count * top_k, launch_dev);
        launch();
    }
    out.download();
    std::vector<int> expected(count);
    std::vector<double> expected_conf(count);
    int prev = anchor;
    for (int row = 0; row < count; ++row) {
        int best = 0;
        double score = -std::numeric_limits<double>::infinity();
        std::vector<double> scores(top_k);
        for (int j = 0; j < top_k; ++j) {
            double s = logits.cpu[row * vocab + j];
            for (int d = 0; d < rank; ++d)
                s += value(input, row * rank + d) * prev_codes[prev * rank + d] * next_codes[j * rank + d];
            scores[(size_t) j] = s;
            if (s > score) { best = j; score = s; }
        }
        double sum = 0;
        for (const double s : scores) sum += std::exp(s - score);
        expected[row] = best;
        expected_conf[(size_t) row] = 1.0 / sum;
        c.ok &= out.cpu[row] == best;
        prev = best;
    }
    launch_dev();
    out.download();
    conf.download();
    double conf_err = 0;
    for (int row = 0; row < count; ++row) {
        c.ok &= out.cpu[row] == expected[row];
        conf_err = std::max(conf_err, std::abs(conf.cpu[row] - expected_conf[(size_t) row]));
    }
    c.ok &= conf_err < 1e-4;
    std::printf("selector: %s, confidence max abs error %.2e\n", c.ok ? "matches CPU" : "parity failure", conf_err);
}

void candidates(Check& c) {
    using namespace qwada::kernels;
    constexpr int count = B - 1;
    Buffer<float> logits(count * vocab);
    I32 baseline(count * top_k), sorted(count * top_k), picks(count);
    Buffer<uint8_t> scratch(top_logit_scratch_bytes(count, vocab));
    Buffer<unsigned> counters(count);
    counters.upload();
    std::uniform_int_distribution<int> score(-2048, 2048);
    for (auto& x : logits.cpu) x = (float) score(c.rng);
    logits.upload();

    std::vector<int> expected(count * top_k), ids(vocab);
    for (int row = 0; row < count; ++row) {
        std::iota(ids.begin(), ids.end(), 0);
        const float* x = logits.cpu.data() + row * vocab;
        std::partial_sort(ids.begin(), ids.begin() + top_k, ids.end(),
                          [&](int a, int b) { return x[a] == x[b] ? a < b : x[a] > x[b]; });
        std::copy_n(ids.begin(), top_k, expected.begin() + row * top_k);
    }

    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    SamplerParams p;
    p.top_p = 1;
    p.top_k = p.n_top = top_k;
    p.top_ids = baseline.gpu;
    for (int rows = count; rows >= 1; --rows) {
        for (const bool fast : {false, true}) {
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            if (fast) top_logit_ids(logits.gpu, rows, vocab, top_k, sorted.gpu, scratch.gpu, counters.gpu, stream);
            else sample_tokens(logits.gpu, rows, vocab, nullptr, 0, p, picks.gpu, stream);
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            check(cudaStreamEndCapture(stream, &graph));
            check(cudaGraphInstantiate(&exec, graph, 0));
            auto launch = [&] { check(cudaGraphLaunch(exec, stream)); };
            if (rows == count || rows == 3) {
                std::printf("top-%d, %d rows: ", top_k, rows);
                measure(fast ? "parallel sort" : "captured sampler", (size_t) rows * vocab * sizeof(float), launch,
                        stream);
            } else {
                launch();
                launch();
                check(cudaStreamSynchronize(stream));
            }
            auto& output = fast ? sorted : baseline;
            output.download();
            c.ok &= std::equal(output.cpu.begin(), output.cpu.begin() + rows * top_k, expected.begin());
            check(cudaGraphExecDestroy(exec));
            check(cudaGraphDestroy(graph));
        }
    }
    check(cudaStreamDestroy(stream));
}

// Candidates as indices into a draft-vocabulary row of logits, mapped to token ids in reverse order.
void mapped_selector(Check& c) {
    constexpr int count = B - 1, anchor = top_k, stride = 3 * top_k;
    BF input(count * rank), pred((2 * top_k + 1) * rank), succ(2 * top_k * rank);
    Buffer<float> logits(count * stride);
    Buffer<int> candidates(count * top_k), out(count);
    I32 map(stride), device_anchor(1);
    c.fill(input); c.fill(pred); c.fill(succ);
    std::uniform_real_distribution<float> rand(-1.0f, 1.0f);
    for (auto& x : logits.cpu) x = rand(c.rng);
    for (int i = 0; i < stride; ++i) map.cpu[i] = i < 2 * top_k ? 2 * top_k - 1 - i : -1;
    for (int row = 0; row < count; ++row)
        for (int j = 0; j < top_k; ++j) candidates.cpu[row * top_k + j] = (3 * j + row) % (2 * top_k);
    candidates.cpu[top_k - 1] = 2 * top_k;   // an unused context row never wins
    device_anchor.cpu[0] = anchor;
    logits.upload(); candidates.upload(); map.upload(); device_anchor.upload();
    std::vector<int> expected(count);
    int prev = anchor;
    for (int row = 0; row < count; ++row) {
        int best = -1;
        double score = -std::numeric_limits<double>::infinity();
        for (int j = 0; j < top_k; ++j) {
            const int id = candidates.cpu[row * top_k + j], token = map.cpu[id];
            if (token < 0) continue;
            double s = logits.cpu[row * stride + id];
            for (int d = 0; d < rank; ++d)
                s += value(input, row * rank + d) * value(pred, prev * rank + d) * value(succ, token * rank + d);
            if (s > score) { best = token; score = s; }
        }
        expected[row] = prev = best;
    }
    for (const bool dev : {false, true}) {
        if (dev) select_dev(logits.gpu, candidates.gpu, input.gpu, pred.gpu, succ.gpu, device_anchor.gpu, count, out.gpu,
                            nullptr, nullptr, map.gpu, stride);
        else select(logits.gpu, candidates.gpu, input.gpu, pred.gpu, succ.gpu, anchor, count, out.gpu, nullptr, map.gpu,
                    stride);
        out.download();
        c.ok &= out.cpu == expected;
    }
    std::printf("mapped selector: %s\n", out.cpu == expected ? "matches CPU" : "parity failure");
}

// The draft-vocabulary head: each mapped row the same bits as the whole head's row, an unmapped row -inf.
void draft_vocabulary_head(Check& c, int width) {
    using namespace qwada::kernels;
    const int first_cols = width == a3b.width ? 6 : 7;
    constexpr int rows = 12288, mapped = 10003, count = B - 1;
    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q6_K, width);
    const auto* traits = ggml_get_type_traits(GGML_TYPE_Q6_K);
    Buffer<uint8_t> packed(row_bytes * rows), q8(native_q8_1_bytes(width, count));
    BF input(count * width);
    Buffer<float> full(count * rows), out(count * mapped);
    I32 map(mapped);
    // Fixed packed values keep the reference independent of host quantization and random distributions.
    std::mt19937 rng(502);
    std::vector<float> row(width);
    for (auto& b : packed.cpu) b = (uint8_t) rng();
    for (size_t end = traits->type_size; end <= packed.cpu.size(); end += traits->type_size) {
        const ggml_fp16_t d = ggml_fp32_to_fp16((1 + rng() % 128) / 524288.f);
        std::memcpy(&packed.cpu[end - sizeof(d)], &d, sizeof(d));
    }
    packed.upload();
    for (auto& v : input.cpu) v = bf16_from_f32((int(rng() % 255) - 127) / 128.f);
    input.upload();
    for (int i = 0; i < mapped; ++i) map.cpu[i] = i % 97 == 5 ? -1 : int(rng() % rows);
    map.upload();
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    native_quantize_q8_1_bf16(input.gpu, q8.gpu, width, count, stream);
    bool same = true;
    for (int cols = 1; cols <= count; ++cols) {
        native_q6_k_mmvq(packed.gpu, q8.gpu, full.gpu, width, rows, cols, stream);
        native_q6_k_mmvq_rows_multi(packed.gpu, map.gpu, q8.gpu, out.gpu, width, mapped, cols, stream);
        check(cudaStreamSynchronize(stream));
        full.download();
        out.download();
        for (int j = 0; j < cols; ++j)
            for (int i = 0; i < mapped; ++i) {
                const float got = out.cpu[(size_t) j * mapped + i];
                const int id = map.cpu[i];
                same &= id < 0 ? std::isinf(got) && got < 0
                               : std::memcmp(&got, &full.cpu[(size_t) j * rows + id], sizeof got) == 0;
            }
    }
    const auto reference = out.cpu;
    for (int cols = first_cols; cols <= count; ++cols) {
        check(cudaMemsetAsync(out.gpu, 0, out.cpu.size() * sizeof(float), stream));
        q6k_draft_head(packed.gpu, map.gpu, q8.gpu, out.gpu, width, mapped, cols, stream);
        check(cudaStreamSynchronize(stream));
        out.download();
        same &= std::memcmp(reference.data(), out.cpu.data(), (size_t) cols * mapped * sizeof(float)) == 0;
    }
    q8.download();
    uint64_t hash = 14695981039346656037ull;
    for (float v : out.cpu) {
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        hash = (hash ^ bits) * 1099511628211ull;
    }
    c.ok &= hash == (width == a3b.width ? 0xa2aeb4686e3d7dadull : 0xce0523ce0b1705ceull);
    struct Q81 { ggml_fp16_t d, s; int8_t qs[32]; };
    static_assert(sizeof(Q81) == 36);
    double abs = 0, rel = 0;
    std::vector<double> column(width);
    for (int j = 0; j < count; ++j) {
        const size_t offset = j * native_q8_1_bytes(width, 1);
        native_q6_k_mmvq_rows_multi(packed.gpu, map.gpu, q8.gpu + offset, full.gpu, width, mapped, 1, stream);
        check(cudaStreamSynchronize(stream));
        full.download();
        same &= std::memcmp(full.cpu.data(), &out.cpu[j * mapped], mapped * sizeof(float)) == 0;
        for (int k = 0; k < width; k += 32) {
            Q81 block;
            std::memcpy(&block, &q8.cpu[offset + (k / 32) * sizeof(block)], sizeof(block));
            const double scale = ggml_fp16_to_fp32(block.d);
            for (int l = 0; l < 32; ++l) column[k + l] = scale * block.qs[l];
        }
        for (int i = 0; i < mapped; ++i) {
            if (map.cpu[i] < 0) continue;
            traits->to_float(&packed.cpu[map.cpu[i] * row_bytes], row.data(), width);
            const double dot = std::inner_product(row.begin(), row.end(), column.begin(), 0.0);
            const double error = std::fabs(out.cpu[j * mapped + i] - dot);
            abs = std::max(abs, error);
            rel = std::max(rel, error / std::max(1e-4, std::fabs(dot)));
            c.ok &= error < 1e-5;
        }
    }
    c.ok &= same;
    std::printf("draft-vocabulary head width %d: %s, hash %016llx, CPU max abs %.7g rel %.7g (floor 1e-4)\n",
                width, same ? "bitwise" : "parity failure", (unsigned long long) hash, abs, rel);

    // the target head's geometry: the whole head against the base and context rows and against every draft row
    const size_t head_bytes = row_bytes * vocab;
    Buffer<uint8_t> head(head_bytes);
    for (size_t r = 0; r < vocab; r += rows)
        std::memcpy(&head.cpu[r * row_bytes], packed.cpu.data(), std::min<size_t>(rows, vocab - r) * row_bytes);
    head.upload();
    Buffer<float> logits((size_t) count * vocab);
    const size_t n_base = width == a3b.width ? 40282 : 40525;
    const size_t n_all = width == a3b.width ? 106056 : 106299;
    I32 base(n_base + context_rows), all(n_all + context_rows);
    for (size_t i = 0; i < base.cpu.size(); ++i) base.cpu[i] = i < n_base ? (int) (i * 6) : -1;
    for (size_t i = 0; i < all.cpu.size(); ++i) all.cpu[i] = (int) (i * 2);
    base.upload();
    all.upload();
    for (int i = 0; i < 150; ++i)
        native_q6_k_mmvq(head.gpu, q8.gpu, logits.gpu, width, vocab, count, stream);
    measure("head, 7 rows, whole vocabulary", head_bytes, [&] {
        native_q6_k_mmvq(head.gpu, q8.gpu, logits.gpu, width, vocab, count, stream);
    }, stream);
    for (const I32* ids : {&base, &all}) {
        const int n = (int) ids->cpu.size();
        for (int cols = first_cols; cols <= count; ++cols) {
            std::printf("draft head width %d, columns %d, rows %d\n", width, cols, n);
            measure(ids == &base ? "head, base + context" : "head, all draft rows", row_bytes * n, [&] {
                native_q6_k_mmvq_rows_multi(head.gpu, ids->gpu, q8.gpu, logits.gpu, width, n, cols, stream);
            }, stream);
            check(cudaStreamSynchronize(stream));
            logits.download();
            const std::vector<float> expected(logits.cpu.begin(), logits.cpu.begin() + cols * n);
            check(cudaMemsetAsync(logits.gpu, 0, cols * n * sizeof(float), stream));
            measure(ids == &base ? "warp, base + context" : "warp, all draft rows", row_bytes * n, [&] {
                q6k_draft_head(head.gpu, ids->gpu, q8.gpu, logits.gpu, width, n, cols, stream);
            }, stream);
            logits.download();
            c.ok &= std::memcmp(expected.data(), logits.cpu.data(), expected.size() * sizeof(float)) == 0;
        }
    }
    check(cudaStreamDestroy(stream));
}

// Compare in-place reads of each window width with single-token reads and a double-precision reference.
template <int Shape>
void bf16_hc_read(Check& c) {
    using namespace qwada::kernels;
    namespace q4 = qwada::models::qwen4exp;
    q4::active_shape_index_ref() = Shape;
    fused_gr_check();
    constexpr int hidden = q4::kShapes[Shape].embd, lr = q4::kShapes[Shape].lr, D = hc * hidden;
    std::mt19937 rng(502);
    auto sample = [&] { return (int(rng() % 65537) - 32768) / 16384.f; };
    BF down(lr * D), up(D * lr), inject(hc * D);
    Buffer<float> norm(D), R(B * D), bo(B * hidden), inj(B * hc), xn(B * D);
    for (auto& w : down.cpu) w = bf16_from_f32(0.02f * sample());
    for (auto& w : up.cpu) w = bf16_from_f32(0.05f * sample());
    for (auto& w : inject.cpu) w = bf16_from_f32(0.02f * sample());
    for (auto& x : norm.cpu) x = 1.0f + 0.1f * sample();
    for (auto& x : R.cpu) x = sample();
    for (auto& x : bo.cpu) x = 0.5f * sample();
    for (auto& x : inj.cpu) x = 2.0f * sample();
    down.upload(); up.upload(); inject.upload(); norm.upload(); R.upload(); bo.upload(); inj.upload();
    struct Set {
        Buffer<float> R_out{B * D}, lo{B * lr}, rs{B * hc}, inject{B * hc}, mixed{B * hidden};
    } multi, single;
    auto args = [&](Set& s, bool apply) {
        std::array<FusedGrArgs, B> a{};
        for (int t = 0; t < B; ++t) {
            FusedGrArgs& x = a[t];
            x.R = R.gpu + (size_t) t * D; x.R_out = s.R_out.gpu + (size_t) t * D; x.apply = apply;
            x.bo_prev = bo.gpu + (size_t) t * hidden; x.inj_prev = inj.gpu + (size_t) t * hc;
            x.w_norm = norm.gpu; x.w_down = down.gpu; x.w_up = up.gpu; x.w_inject = inject.gpu;
            x.lo = s.lo.gpu + (size_t) t * lr; x.rs = s.rs.gpu + (size_t) t * hc;
            x.inject_out = s.inject.gpu + (size_t) t * hc; x.mixed = s.mixed.gpu + (size_t) t * hidden;
        }
        return a;
    };
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    bool equal = true;
    uint64_t hash = 14695981039346656037ull;
    double abs = 0, rel = 0;
    auto compare = [&](float got, double expected) {
        const double delta = std::abs(got - expected);
        abs = std::max(abs, delta);
        rel = std::max(rel, delta / std::max(1e-4, std::abs(expected)));
        c.ok &= delta < 2e-5;
    };
    for (const bool apply : {false, true}) {
        auto m = args(multi, apply);
        const auto one = args(single, apply);
        for (const FusedGrArgs& a : one) fused_gr_read(a, stream);
        // Use the same buffer for the residual input and output, as the draft graph does.
        for (int t = 0; t < B; ++t) m[t].R = m[t].R_out;
        for (int width = 1; width <= B; ++width) {
            check(cudaMemcpyAsync(multi.R_out.gpu, R.gpu, R.cpu.size() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            fused_gr_read_multi(m.data(), width, xn.gpu, stream);
            check(cudaStreamSynchronize(stream));
            for (auto [x, y] : {std::pair{&multi.lo, &single.lo}, {&multi.rs, &single.rs},
                                {&multi.inject, &single.inject}, {&multi.mixed, &single.mixed}, {&multi.R_out, &single.R_out}}) {
                if (!apply && x == &multi.R_out) continue;
                x->download();
                y->download();
                const size_t n = x->cpu.size() / B * width;
                equal &= std::memcmp(x->cpu.data(), y->cpu.data(), n * sizeof(float)) == 0;
                for (size_t i = 0; i < n; ++i) {
                    uint32_t bits;
                    std::memcpy(&bits, &x->cpu[i], sizeof(bits));
                    hash = (hash ^ bits) * 1099511628211ull;
                }
            }
        }
        auto sigmoid = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
        auto dot = [](const BF& weights, int row, const std::vector<double>& x) {
            double sum = 0;
            for (size_t i = 0; i < x.size(); ++i)
                sum += f32_from_bf16(weights.cpu[row * x.size() + i]) * x[i];
            return sum;
        };
        std::vector<double> normalized(D), low(lr);
        for (int t = 0; t < B; ++t) {
            for (int h = 0; h < hc; ++h) {
                const double scale = apply ? 2 * sigmoid(double(inj.cpu[t * hc + h]) / hc) : 0;
                double ss = 0;
                for (int j = 0; j < hidden; ++j) {
                    const int i = h * hidden + j;
                    const double x = R.cpu[t * D + i] + scale * bo.cpu[t * hidden + j];
                    ss += x * x;
                    normalized[i] = x * norm.cpu[i];
                    if (apply) compare(multi.R_out.cpu[t * D + i], x);
                }
                const double rs = 1.0 / std::sqrt(ss / hidden + 1e-6);
                compare(multi.rs.cpu[t * hc + h], rs);
                for (int j = 0; j < hidden; ++j) normalized[h * hidden + j] *= rs;
            }
            for (int h = 0; h < hc; ++h) compare(multi.inject.cpu[t * hc + h], dot(inject, h, normalized));
            for (int i = 0; i < lr; ++i) {
                const double x = dot(down, i, normalized) / hc;
                low[i] = x * sigmoid(x);
                compare(multi.lo.cpu[t * lr + i], low[i]);
            }
            for (int j = 0; j < hidden; ++j) {
                double sum = 0;
                for (int h = 0; h < hc; ++h) {
                    const int i = h * hidden + j;
                    sum += normalized[i] * sigmoid(dot(up, i, low));
                }
                compare(multi.mixed.cpu[t * hidden + j], sum / hc);
            }
        }
    }
    constexpr uint64_t expected = Shape == q4::kA3bShape ? 0x42040573e8b08991ull : 0x9d89a717b7583d9cull;
    c.ok &= equal && hash == expected;
    std::printf("BF16 hyper-connection read, width %d: %s, hash %016llx, CPU max abs %.7g rel %.7g (floor 1e-4)\n",
                hidden, equal && hash == expected ? "bitwise" : "parity failure", (unsigned long long) hash, abs, rel);
    // Replay one draft block's worth of reads at each width.
    const auto m = args(multi, true);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < 11; ++i) fused_gr_read_multi(m.data(), B, xn.gpu, stream);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    for (int warm = 0; warm < 400; ++warm) check(cudaGraphLaunch(exec, stream));   // clocks up
    const char* label = Shape == q4::kA3bShape ? "DMTP hyper-connection reads, 11 x 8 tokens"
                                               : "Flash hyper-connection reads, 11 x 8 tokens";
    measure(label, (size_t) 11 * (2 * lr + hc) * D * 2, [&] {
        check(cudaGraphLaunch(exec, stream));
    }, stream);
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
}

void context_projection(Check& c) {
    constexpr int n = 2 * kv, pos = W - 3;
    BF x(B * H), w(taps * n * H), norms(taps * dim), projected(taps * B * n);
    BF keys(taps * W * kv), values(taps * W * kv);
    std::mt19937 rng(156);
    auto fill = [&](BF& b, float scale) {
        for (auto& u : b.cpu) u = bf16_from_f32((int(rng() % 65537) - 32768) * scale);
        b.upload();
    };
    fill(x, 1.f / 32768); fill(w, 1.f / 1048576); fill(norms, 1.f / 32768);
    auto separate = [&] {
        for (int i = 0; i < taps; ++i) {
            uint16_t* y = projected.gpu + i * B * n;
            project(w.gpu + i * n * H, x.gpu, y, B, n, H, nullptr);
            qkv(y, nullptr, norms.gpu + i * dim, nullptr, keys.gpu + i * W * kv, values.gpu + i * W * kv, B, pos, nullptr);
        }
    };
    const size_t bytes = 2 * (taps * (n * H + dim + B * n) + B * H);
    measure("Context KV, separate", bytes, separate);
    // Repeat the same inputs through a full prompt tile and its partial successor.
    for (int i = 0; i < taps; ++i)
        for (int r = B; r <= 2 * B; r += B)
            qkv(projected.gpu + i * B * n, nullptr, norms.gpu + i * dim, nullptr, keys.gpu + i * W * kv,
                values.gpu + i * W * kv, r == B ? B : 1, pos + r, nullptr);
    projected.download(); keys.download(); values.download();
    uint64_t hash = 14695981039346656037ull;
    for (uint16_t u : projected.cpu) hash = (hash ^ u) * 1099511628211ull;
    c.ok &= hash == 0x640e2163f2bf5436ull;

    ContextLayers layers;
    BF input(W * H), scratch(taps * W * n), k(taps * W * kv), v(taps * W * kv);
    for (int i = 0; i < taps; ++i)
        layers.layer[i] = {w.gpu + i * n * H, norms.gpu + i * dim, k.gpu + i * W * kv, v.gpu + i * W * kv};
    for (int r = 0; r < W / B; ++r)
        std::copy(x.cpu.begin(), x.cpu.end(), input.cpu.begin() + r * B * H);
    input.upload();
    auto batch = [&](int start, int rows) {
        append_context(layers, input.gpu + start * H, scratch.gpu, rows, pos + start, nullptr);
    };
    measure("Context KV, batched", bytes, [&] { batch(0, B); });
    const size_t prompt_bytes = 2 * (taps * (n * H + dim + W * n) + W * H);
    measure("Context KV, prompt", prompt_bytes, [&] { batch(0, W); });
    scratch.download();
    for (int i = 0; i < taps; ++i)
        for (int r = 0; r < W; r += B)
            c.ok &= std::equal(projected.cpu.begin() + i * B * n, projected.cpu.begin() + (i + 1) * B * n,
                               scratch.cpu.begin() + (i * W + r) * n);
    // Slide the last token through the window, then cross a tile boundary and the cache wrap.
    int mismatches = 0;
    for (int rows = 1; rows <= 2 * B + 1; ++rows) {
        const int start = std::max(0, B - rows);
        check(cudaMemset(k.gpu, 0, k.cpu.size() * sizeof(uint16_t)));
        check(cudaMemset(v.gpu, 0, v.cpu.size() * sizeof(uint16_t)));
        batch(start, rows);
        check(cudaMemcpy(scratch.cpu.data(), scratch.gpu, taps * rows * n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        k.download(); v.download();
        for (int i = 0; i < taps; ++i) {
            for (int r = 0; r < rows; ++r) {
                const int a = (i * rows + r) * n, b = (i * B + (start + r) % B) * n;
                for (int j = 0; j < n; ++j) mismatches += scratch.cpu[a + j] != projected.cpu[b + j];
            }
            for (int r = -1; r <= rows; ++r) {
                const int offset = (i * W + (pos + start + r) % W) * kv;
                const bool live = r >= 0 && r < rows;
                for (int j = offset; j < offset + kv; ++j) {
                    mismatches += k.cpu[j] != (live ? keys.cpu[j] : 0);
                    mismatches += v.cpu[j] != (live ? values.cpu[j] : 0);
                }
            }
        }
    }
    c.ok &= mismatches == 0;
    std::printf("Context KV hash %016llx, mismatches %d\n", (unsigned long long) hash, mismatches);

    batch(0, B);
    scratch.download(); k.download(); v.download();
    std::vector<double> ref(taps * B * n);
    double max_abs = 0, max_rel = 0;
    auto compare = [&](double a, double b) {
        max_abs = std::max(max_abs, std::abs(a - b));
        max_rel = std::max(max_rel, std::abs(a - b) / std::max(1e-4, std::abs(b)));
    };
    for (int i = 0; i < taps; ++i) for (int r = 0; r < B; ++r) {
        const int base = (i * B + r) * n, dst = (i * W + (pos + r) % W) * kv;
        for (int j = 0; j < n; ++j) {
            double sum = 0;
            for (int z = 0; z < H; ++z) sum += value(x, r * H + z) * value(w, (i * n + j) * H + z);
            compare(value(scratch, base + j), sum);
            ref[base + j] = round_bf(sum);
        }
        for (int h = 0; h < kv; h += dim) {
            double ss = 0;
            for (int j = 0; j < dim; ++j) ss += std::pow(ref[base + h + j], 2);
            auto normed = [&](int j) {
                return round_bf(ref[base + h + j] * value(norms, i * dim + j) / std::sqrt(ss / dim + 1e-6));
            };
            for (int j = 0; j < dim / 2; ++j) {
                const double a = normed(j), b = normed(j + dim / 2);
                const double angle = (pos + r) * std::pow(1e7, -2.0 * j / dim);
                compare(value(k, dst + h + j), a * std::cos(angle) - b * std::sin(angle));
                compare(value(k, dst + h + j + dim / 2), b * std::cos(angle) + a * std::sin(angle));
            }
        }
        for (int j = 0; j < kv; ++j) compare(value(v, dst + j), ref[base + kv + j]);
    }
    std::printf("Context KV vs CPU: max abs %.7g rel %.7g (floor 1e-4)\n", max_abs, max_rel);
    c.ok &= max_abs < 0.03;
}

// Compare the prompt tiles with the same rows projected one decode block at a time.
void prompt_projection(Check& c, int n, int in, uint64_t expected_hash) {
    constexpr int rows = W;
    static_assert(rows % B == 0);
    BF x(rows * in), weight(n * in), y(rows * n), reference(rows * n);
    std::mt19937 rng(297);
    for (auto& a : x.cpu) a = bf16_from_f32((int(rng() % 65537) - 32768) / 32768.f);
    for (auto& a : weight.cpu) a = bf16_from_f32((int(rng() % 65537) - 32768) / 1048576.f);
    x.upload();
    weight.upload();
    for (int r = 0; r < rows; r += B)
        project(weight.gpu, x.gpu + r * in, reference.gpu + r * n, B, n, in, nullptr);
    reference.download();
    uint64_t hash = 14695981039346656037ull;
    for (auto a : reference.cpu) hash = (hash ^ a) * 1099511628211ull;
    c.ok &= hash == expected_hash;
    auto run = [&](int offset, int count) {
        project(weight.gpu, x.gpu + offset * in, y.gpu, count, n, in, nullptr);
    };
    measure("Prompt projection", 2 * (x.cpu.size() + weight.cpu.size() + y.cpu.size()), [&] { run(0, rows); });
    y.download();
    c.ok &= y.cpu == reference.cpu;
    double max_abs = 0, max_rel = 0;
    for (int i = 0; i < 256; ++i) {
        const int r = rng() % rows, j = rng() % n;
        double sum = 0;
        for (int k = 0; k < in; ++k) sum += value(x, r * in + k) * value(weight, j * in + k);
        const double delta = std::abs(value(y, r * n + j) - sum);
        max_abs = std::max(max_abs, delta);
        max_rel = std::max(max_rel, delta / std::max(1.e-4, std::abs(sum)));
    }
    c.ok &= max_abs < 0.03;
    for (int count : {B + 1, 15, 16, 17, 31, 32, 33, rows - 7}) {
        check(cudaMemset(y.gpu, 0xff, y.cpu.size() * sizeof(uint16_t)));
        run(7, count);
        y.download();
        c.ok &= std::equal(y.cpu.begin(), y.cpu.begin() + count * n, reference.cpu.begin() + 7 * n);
        c.ok &= std::all_of(y.cpu.begin() + count * n, y.cpu.end(), [](uint16_t a) { return a == 0xffff; });
    }
    std::printf("Prompt %d x %d x %d hash %016llx, CPU max abs %.7g rel %.7g (floor 1e-4)\n",
                rows, n, in, (unsigned long long) hash, max_abs, max_rel);
}

void projection(Check& c) {
    constexpr int rows = 2 * B + 1, n = 256, in = 128;
    BF weight(n * in), x(rows * in), y(rows * n);
    c.fill(weight); c.fill(x);
    project(weight.gpu, x.gpu, y.gpu, rows, n, in, nullptr);
    std::vector<double> expected(rows * n);
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < n; ++j) {
            double sum = 0;
            for (int k = 0; k < in; ++k) sum += value(weight, (size_t) j * in + k) * value(x, (size_t) r * in + k);
            expected[(size_t) r * n + j] = round_bf(sum);
        }
    }
    c.compare("skinny projection", y, expected, 0.03);
    BF previous(rows * n);
    project_warp(weight.gpu, x.gpu, previous.gpu, rows, n, in, nullptr);
    previous.download();
    std::vector<double> warp_values(rows * n);
    for (size_t i = 0; i < warp_values.size(); ++i) warp_values[i] = value(previous, i);
    c.compare("skinny projection against the warp-per-channel kernel", y, warp_values, 0.03);
    const auto full = y.cpu;
    for (int r = 0; r < rows; ++r)
        project(weight.gpu, x.gpu + r * in, y.gpu + r * n, 1, n, in, nullptr);
    y.download();
    c.ok &= y.cpu == full;

    // hot: one weight copy back to back; cold: copies past the L2 in turn
    auto benchmark = [&](const char* label, int n, int in) {
        BF weight_big((size_t) n * in), x_big(B * in), y_big(B * n), y_warp(B * n);
        c.fill(weight_big); c.fill(x_big);
        const size_t wbytes = (size_t) n * in * 2, bytes = 2 * ((size_t) n * in + B * in + B * n);
        const int copies = (int) std::max<size_t>(2, ((size_t) 192 << 20) / wbytes + 1);
        uint16_t* cold = nullptr;
        check(cudaMalloc((void**) &cold, wbytes * copies));
        for (int i = 0; i < copies; ++i)
            check(cudaMemcpy(cold + (size_t) i * n * in, weight_big.gpu, wbytes, cudaMemcpyDeviceToDevice));
        int turn = 0;
        const std::string name(label);
        measure((name + ", warp per channel, hot").c_str(), bytes, [&] {
            project_warp(weight_big.gpu, x_big.gpu, y_warp.gpu, B, n, in, nullptr);
        });
        measure((name + ", hot").c_str(), bytes, [&] {
            project(weight_big.gpu, x_big.gpu, y_big.gpu, B, n, in, nullptr);
        });
        measure((name + ", warp per channel, cold").c_str(), bytes, [&] {
            project_warp(cold + (size_t) (turn++ % copies) * n * in, x_big.gpu, y_warp.gpu, B, n, in, nullptr);
        });
        measure((name + ", cold").c_str(), bytes, [&] {
            project(cold + (size_t) (turn++ % copies) * n * in, x_big.gpu, y_big.gpu, B, n, in, nullptr);
        });
        check(cudaFree(cold));
        project_warp(weight_big.gpu, x_big.gpu, y_warp.gpu, B, n, in, nullptr);
        project(weight_big.gpu, x_big.gpu, y_big.gpu, B, n, in, nullptr);
        y_warp.download();
        y_big.download();
        const auto full = y_big.cpu;
        double max_warp = 0;
        size_t differ = 0;
        for (size_t i = 0; i < full.size(); ++i) {
            const double a = value(y_big, i), b = value(y_warp, i);
            differ += full[i] != y_warp.cpu[i];
            max_warp = std::max(max_warp, std::fabs(a - b) / std::max(1e-4, std::fabs(b)));
        }
        std::printf("%s: %zu of %zu outputs differ from the warp-per-channel kernel's, max relative %.3g\n", label, differ,
                    full.size(), max_warp);
        c.ok &= max_warp <= 0.02;
        double max_abs = 0, max_rel = 0;
        for (int r = 0; r < B; ++r) for (int j : {0, 1, n / 2, n - 1}) {
            double sum = 0;
            for (int k = 0; k < in; ++k) sum += value(weight_big, (size_t) j * in + k) * value(x_big, r * in + k);
            const double error = std::fabs(value(y_big, r * n + j) - sum);
            max_abs = std::max(max_abs, error);
            max_rel = std::max(max_rel, error / std::max(1e-4, std::fabs(sum)));
            c.ok &= error <= 0.0001 + 0.004 * std::fabs(sum);
        }
        std::printf("%s (sampled channels): max abs %.7g, max relative %.7g (floor 1e-4)\n", label, max_abs, max_rel);
        for (int prefix = 1; prefix < B; ++prefix) {
            project(weight_big.gpu, x_big.gpu, y_big.gpu, prefix, n, in, nullptr);
            y_big.download();
            c.ok &= std::equal(y_big.cpu.begin(), y_big.cpu.begin() + prefix * n, full.begin());
        }
    };
    benchmark("skinny projection, gate_up geometry", 2 * ff, H);
    benchmark("skinny projection, down geometry", H, ff);
    benchmark("skinny projection, qkv geometry", H + 2 * kv, H);
    benchmark("skinny projection, out geometry", H, H);
    benchmark("skinny projection, conv geometry", conv_coeffs, H);
    benchmark("skinny projection, context geometry", H, taps * H);
}

void fill_draft_projection(Buffer<uint8_t>& packed, BF& input) {
    std::mt19937 rng(155);
    for (auto& v : packed.cpu) v = (uint8_t) rng();
    const uint16_t dm[] = {0x1400, 0x2400};
    for (size_t i = 0; i < packed.cpu.size(); i += ggml_row_size(GGML_TYPE_Q4_K, 256))
        std::memcpy(packed.cpu.data() + i, dm, sizeof(dm));
    for (auto& v : input.cpu) v = bf16_from_f32((int(rng() % 65537) - 32768) / 32768.f);
    packed.upload();
    input.upload();
}

void dmtp_prompt_projection(Check& c, int out, int in, uint64_t expected) {
    constexpr int rows = 256;
    const size_t stride = ggml_row_size(GGML_TYPE_Q4_K, in);
    Buffer<uint8_t> packed(stride * out);
    BF input(rows * in), original(rows * out), batched(rows * out);
    Buffer<uint8_t> q8(rows * qwada::kernels::native_q8_1_bytes(in));
    fill_draft_projection(packed, input);
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const size_t bytes = packed.cpu.size() + 2ull * rows * (in + out);
    measure("DMTP prompt, eight at a time", bytes, [&] {
        for (int r = 0; r < rows; r += B)
            project_q4_k(packed.gpu, input.gpu + r * in, original.gpu + r * out, B, out, in, q8.gpu, stream);
    }, stream);
    original.download();
    uint64_t hash = 14695981039346656037ull;
    for (auto v : original.cpu) hash = (hash ^ v) * 1099511628211ull;
    std::printf("DMTP prompt %d x %d reference hash %016llx\n", in, out, (unsigned long long) hash);
    c.ok &= hash == expected;
    auto run = [&](int n, int offset) {
        qwada::kernels::native_quantize_q8_1_bf16(input.gpu + offset * in, q8.gpu, n * in, 1, stream);
        qwada::kernels::native_q4_k_prompt_bf16(packed.gpu, q8.gpu, batched.gpu, in, out, n, stream);
    };
    for (int n : {16, 120, 128, 248, rows}) {
        check(cudaMemsetAsync(batched.gpu, 0, rows * out * sizeof(uint16_t), stream));
        const int offset = n == rows ? 0 : 7;
        if (n == rows) measure("DMTP prompt, batched", bytes, [&] { run(n, offset); }, stream);
        else run(n, offset);
        check(cudaStreamSynchronize(stream));
        batched.download();
        c.ok &= std::equal(batched.cpu.begin(), batched.cpu.begin() + n * out, original.cpu.begin() + offset * out);
        c.ok &= std::all_of(batched.cpu.begin() + n * out, batched.cpu.end(), [](uint16_t x) { return x == 0; });
    }
    check(cudaStreamDestroy(stream));
    std::vector<float> weight(in);
    const auto* traits = ggml_get_type_traits(GGML_TYPE_Q4_K);
    double square = 0, signal = 0, max_abs = 0, max_rel = 0;
    for (int j = 0; j < out; j += 29) {
        traits->to_float(packed.cpu.data() + j * stride, weight.data(), in);
        for (int r = 0; r < rows; r += 5) {
            double ref = 0;
            for (int k = 0; k < in; ++k) ref += double(weight[k]) * value(input, r * in + k);
            const double error = std::abs(value(batched, r * out + j) - ref);
            square += error * error;
            signal += ref * ref;
            max_abs = std::max(max_abs, error);
            max_rel = std::max(max_rel, error / std::max(1e-4, std::abs(ref)));
        }
    }
    const double nrms = std::sqrt(square / signal);
    c.ok &= nrms <= 0.02;
    std::printf("DMTP prompt %d x %d vs CPU: max abs %.7g, max rel %.7g, NRMS %.7g, exact GPU %d\n",
                in, out, max_abs, max_rel, nrms, int(original.cpu == batched.cpu));
}

void quantized_projection(Check& c, const char* name, int out, int in) {
    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q4_K, in);
    const auto* traits = ggml_get_type_traits(GGML_TYPE_Q4_K);
    BF weight((size_t) out * in), input(B * in), output(B * out), baseline(B * out);
    Buffer<uint8_t> packed(row_bytes * out), q8(qwada::kernels::native_q8_1_bytes(in, B));
    Buffer<float> staging(B * std::max(out, in));
    c.fill(weight);
    c.fill(input);
    std::vector<float> row(in);
    for (int j = 0; j < out; ++j) {
        for (int k = 0; k < in; ++k) row[k] = f32_from_bf16(weight.cpu[(size_t) j * in + k]);
        traits->from_float_ref(row.data(), packed.cpu.data() + (size_t) j * row_bytes, in);
    }
    packed.upload();

    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto launch = [&](const uint16_t* src, uint16_t* dst, int rows) {
        project_q4_k(packed.gpu, src, dst, rows, out, in, q8.gpu, stream);
    };
    const size_t bytes = row_bytes * out + 2ull * B * (in + out);
    auto reference = [&](int rows) {
        widen(input.gpu, staging.gpu, rows * in, stream);
        qwada::kernels::native_quantize_q8_1(staging.gpu, q8.gpu, in, rows, stream);
        qwada::kernels::native_q4_k_mmvq(packed.gpu, q8.gpu, staging.gpu, in, out, rows, stream);
        qwada::kernels::f32_to_bf16_bulk(staging.gpu, baseline.gpu, rows * out, stream);
    };
    measure("Original Q4_K projection", bytes, [&] { reference(B); }, stream);
    measure(name, bytes, [&] { launch(input.gpu, output.gpu, B); }, stream);
    output.download();
    baseline.download();
    c.ok &= output.cpu == baseline.cpu;
    project(weight.gpu, input.gpu, baseline.gpu, B, out, in, stream);
    check(cudaStreamSynchronize(stream));
    baseline.download();

    const auto full = output.cpu;
    double abs_bf16 = 0, rel_bf16 = 0, abs_cpu = 0, rel_cpu = 0, square = 0, signal = 0;
    for (size_t i = 0; i < full.size(); ++i) {
        const double got = value(output, i), ref = value(baseline, i);
        const double error = std::fabs(got - ref);
        abs_bf16 = std::max(abs_bf16, error);
        rel_bf16 = std::max(rel_bf16, error / std::max(1e-4, std::fabs(ref)));
        c.ok &= std::isfinite(got);
    }
    for (int j : {0, 1, out / 8, out / 4, out / 2, out - 2, out - 1}) {
        traits->to_float(packed.cpu.data() + (size_t) j * row_bytes, row.data(), in);
        for (int r = 0; r < B; ++r) {
            double ref = 0;
            for (int k = 0; k < in; ++k) ref += row[k] * value(input, r * in + k);
            const double error = std::fabs(value(output, r * out + j) - ref);
            abs_cpu = std::max(abs_cpu, error);
            rel_cpu = std::max(rel_cpu, error / std::max(1e-4, std::fabs(ref)));
            square += error * error;
            signal += ref * ref;
        }
    }
    const double nrms = std::sqrt(square / signal);
    c.ok &= nrms <= 0.02;
    std::printf("%s against BF16: max abs %.7g, max rel %.7g (floor 1e-4)\n", name, abs_bf16, rel_bf16);
    std::printf("%s against CPU (sampled channels): max abs %.7g, max rel %.7g (floor 1e-4), NRMS %.7g\n",
                name, abs_cpu, rel_cpu, nrms);
    for (int rows = 1; rows < B; ++rows) {
        reference(rows);
        launch(input.gpu, output.gpu, rows);
        check(cudaStreamSynchronize(stream));
        output.download();
        baseline.download();
        c.ok &= std::equal(output.cpu.begin(), output.cpu.begin() + rows * out, baseline.cpu.begin());
        c.ok &= std::equal(output.cpu.begin(), output.cpu.begin() + rows * out, full.begin());
    }
    for (int r = 0; r < B; ++r) launch(input.gpu + r * in, output.gpu + r * out, 1);
    check(cudaStreamSynchronize(stream));
    output.download();
    c.ok &= output.cpu == full;
    check(cudaStreamDestroy(stream));
}

// The draft reuses the same quantized columns across projections. Measure the matrix product alone.
void draft_q4_rows(Check& c, int in, std::initializer_list<int> sizes, uint64_t expected) {
    using namespace qwada::kernels;
    const int rows = *std::max_element(sizes.begin(), sizes.end());
    const size_t stride = ggml_row_size(GGML_TYPE_Q4_K, in);
    const auto* traits = ggml_get_type_traits(GGML_TYPE_Q4_K);
    Buffer<uint8_t> w(rows * stride), q8(native_q8_1_bytes(in, B));
    BF x(B * in), out(B * rows);
    Buffer<float> ref(B * rows);
    fill_draft_projection(w, x);
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    native_quantize_q8_1_bf16(x.gpu, q8.gpu, in, B, stream);
    native_q4_k_mmvq(w.gpu, q8.gpu, ref.gpu, in, rows, B, stream);
    check(cudaStreamSynchronize(stream));
    ref.download();
    q8.download();
    auto run = [&](int n, int width) {
        native_q4_k_mmvq_bf16(w.gpu, q8.gpu, out.gpu, in, n, width, stream);
    };
    uint64_t hash = 14695981039346656037ull;
    bool same = true;
    if (in == dmtp_ff) {
        // The last block of the short projection has one unused warp.
        check(cudaMemsetAsync(out.gpu, 0xa5, out.cpu.size() * sizeof(uint16_t), stream));
        run(rows - 1, B);
        check(cudaStreamSynchronize(stream));
        out.download();
        for (int j = 0; j < B; ++j)
            for (int i = 0; i < rows - 1; ++i)
                same &= out.cpu[j * (rows - 1) + i] == bf16_from_f32(ref.cpu[j * rows + i]);
        same &= std::all_of(out.cpu.end() - B, out.cpu.end(), [](uint16_t v) { return v == 0xa5a5; });
    }
    for (int n : sizes) {
        for (int width = 1; width <= B; ++width) {
            check(cudaMemsetAsync(out.gpu, 0xff, out.cpu.size() * sizeof(uint16_t), stream));
            run(n, width);
            check(cudaStreamSynchronize(stream));
            out.download();
            same &= std::all_of(out.cpu.begin() + width * n, out.cpu.end(), [](uint16_t v) { return v == 0xffff; });
            for (int j = 0; j < width; ++j)
                for (int i = 0; i < n; ++i) {
                    const auto bits = out.cpu[j * n + i];
                    same &= bits == bf16_from_f32(ref.cpu[j * rows + i]);
                    hash = (hash ^ bits) * 1099511628211ull;
                }
        }
        if (n % 4) continue;
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        constexpr int calls = 32;
        for (int i = 0; i < calls; ++i) run(n, B);
        check(cudaStreamEndCapture(stream, &graph));
        check(cudaGraphInstantiate(&exec, graph, 0));
        for (int i = 0; i < 64; ++i) check(cudaGraphLaunch(exec, stream));
        const auto label = std::string("Q4 draft ") + std::to_string(n) + " x " + std::to_string(in);
        measure(label.c_str(), n * stride + q8.cpu.size() + 2 * B * n, [&] {
            check(cudaGraphLaunch(exec, stream));
        }, stream, calls);
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
    }
    run(rows, B);
    check(cudaStreamSynchronize(stream));
    out.download();
    for (int j = 0; j < B; ++j)
        native_q4_k_mmvq_bf16(w.gpu, q8.gpu + j * q8.cpu.size() / B, out.gpu + j * rows, in, rows, 1, stream);
    check(cudaStreamSynchronize(stream));
    const auto full = out.cpu;
    out.download();
    same &= out.cpu == full;
    if (in == dmtp_ff) {
        // With a negative zero weight scale the first dot can be negative zero.
        std::vector<uint8_t> zero(stride);
        const uint16_t dm[] = {0x8000, 0x3c00};
        for (size_t off = 0; off < stride; off += ggml_row_size(GGML_TYPE_Q4_K, 256))
            std::memcpy(zero.data() + off, dm, sizeof(dm));
        BF result(B);
        check(cudaMemcpyAsync(w.gpu, zero.data(), stride, cudaMemcpyHostToDevice, stream));
        native_q4_k_mmvq(w.gpu, q8.gpu, ref.gpu, in, 1, B, stream);
        native_q4_k_mmvq_bf16(w.gpu, q8.gpu, result.gpu, in, 1, B, stream);
        check(cudaStreamSynchronize(stream));
        ref.download();
        result.download();
        for (int j = 0; j < B; ++j)
            same &= result.cpu[j] == 0 && result.cpu[j] == bf16_from_f32(ref.cpu[j]);
    }
    check(cudaStreamDestroy(stream));
    struct Q81 { ggml_fp16_t d, s; int8_t qs[32]; };
    static_assert(sizeof(Q81) == 36);
    std::vector<double> input(B * in);
    for (int i = 0; i < B * in; i += 32) {
        Q81 block;
        std::memcpy(&block, q8.cpu.data() + (i / 32) * sizeof(block), sizeof(block));
        for (int k = 0; k < 32; ++k) input[i + k] = ggml_fp16_to_fp32(block.d) * block.qs[k];
    }
    double abs = 0, rel = 0;
    std::vector<float> row(in);
    for (int i = 0; i < rows; ++i) {
        traits->to_float(w.cpu.data() + i * stride, row.data(), in);
        for (int j = 0; j < B; ++j) {
            const double dot = std::inner_product(row.begin(), row.end(), input.begin() + j * in, 0.0);
            const double delta = std::abs(dot - value(out, j * rows + i));
            abs = std::max(abs, delta);
            rel = std::max(rel, delta / std::max(1e-4, std::abs(dot)));
            c.ok &= delta <= 0.004 * std::abs(dot) + 1e-5;
        }
    }
    c.ok &= same && hash == expected;
    std::printf("Q4 draft %s, hash %016llx, CPU max abs %.7g rel %.7g (floor 1e-4)\n",
                same ? "bitwise" : "parity failure", (unsigned long long) hash, abs, rel);
}

void dmtp_parity(Check& c) {
    constexpr int width = dmtp_q + 2 * dmtp_kv;
    constexpr int position = W + 19, cap = position + B;
    BF x(B * width), wq(dmtp_dim), wk(dmtp_dim);
    BF queries(B * dmtp_q), keys(B * dmtp_kv), values(B * dmtp_kv);
    I64 pos(1);
    c.fill(x); c.fill(wq); c.fill(wk);
    pos.cpu[0] = position;
    pos.upload();
    measure("DMTP Q/K norm and RoPE", (size_t) 4 * B * width, [&] {
        dmtp_qkv(x.gpu, wq.gpu, wk.gpu, queries.gpu, keys.gpu, values.gpu, pos.gpu, nullptr);
    });
    std::vector<double> expected_q(queries.cpu.size()), expected_k(keys.cpu.size());
    for (int row = 0; row < B; ++row) {
        for (int h = 0; h < heads + kv_heads; ++h) {
            const bool is_q = h < heads;
            const size_t start = row * width + h * dmtp_dim;
            const BF& weight = is_q ? wq : wk;
            std::array<double, dmtp_dim> v{};
            double ss = 0;
            for (int j = 0; j < dmtp_dim; ++j) {
                const double p = value(x, start + j);
                ss += p * p;
            }
            for (int j = 0; j < dmtp_dim; ++j)
                v[j] = round_bf(value(x, start + j) * (1 + value(weight, j)) / std::sqrt(ss / dmtp_dim + 1e-6));
            for (int j = 0; j < 32; ++j) {
                const double angle = (position + row) * std::pow(10000000.0, -j / 32.0);
                const double a = v[j], b = v[j + 32];
                v[j] = a * std::cos(angle) - b * std::sin(angle);
                v[j + 32] = b * std::cos(angle) + a * std::sin(angle);
            }
            auto& expected = is_q ? expected_q : expected_k;
            const int offset = is_q ? row * dmtp_q + h * dmtp_dim : row * dmtp_kv + (h - heads) * dmtp_dim;
            for (int j = 0; j < dmtp_dim; ++j) expected[offset + j] = round_bf(v[j]);
        }
    }
    c.compare("DMTP queries against CPU", queries, expected_q, 0.016);
    c.compare("DMTP keys against CPU", keys, expected_k, 0.016);
    values.download();
    for (int r = 0; r < B; ++r)
        for (int j = 0; j < dmtp_kv; ++j)
            c.ok &= values.cpu[r * dmtp_kv + j] == x.cpu[r * width + dmtp_q + dmtp_kv + j];
    const auto q_before = queries.cpu;
    const auto k_before = keys.cpu;
    // Shift the position by one to check that the same token's Q/K at the same position is independent of its row.
    pos.cpu[0] = position - 1;
    pos.upload();
    check(cudaMemcpy(x.gpu + width, x.gpu, width * sizeof(uint16_t), cudaMemcpyDeviceToDevice));
    dmtp_qkv(x.gpu, wq.gpu, wk.gpu, queries.gpu, keys.gpu, values.gpu, pos.gpu, nullptr);
    queries.download(); keys.download();
    c.ok &= std::equal(q_before.begin(), q_before.begin() + dmtp_q, queries.cpu.begin() + dmtp_q);
    c.ok &= std::equal(k_before.begin(), k_before.begin() + dmtp_kv, keys.cpu.begin() + dmtp_kv);

    BF context_input(B * 2 * dmtp_kv), ring_k(W * dmtp_kv), ring_v(W * dmtp_kv);
    check(cudaMemcpy2D(context_input.gpu, 2 * dmtp_kv * sizeof(uint16_t), x.gpu + dmtp_q,
                       width * sizeof(uint16_t), 2 * dmtp_kv * sizeof(uint16_t), B, cudaMemcpyDeviceToDevice));
    constexpr int wrap = W - B / 2;
    pos.cpu[0] = wrap;
    pos.upload();
    dmtp_qkv(x.gpu, wq.gpu, wk.gpu, queries.gpu, keys.gpu, values.gpu, pos.gpu, nullptr);
    measure("DMTP context KV append", (size_t) 8 * B * dmtp_kv, [&] {
        dmtp_context_kv(context_input.gpu, wk.gpu, ring_k.gpu, ring_v.gpu, B, wrap, W, nullptr);
    });
    keys.download(); values.download(); ring_k.download(); ring_v.download();
    for (int r = 0; r < B; ++r) {
        const int cell = (wrap + r) % W;
        c.ok &= std::equal(keys.cpu.begin() + r * dmtp_kv, keys.cpu.begin() + (r + 1) * dmtp_kv,
                           ring_k.cpu.begin() + cell * dmtp_kv);
        c.ok &= std::equal(values.cpu.begin() + r * dmtp_kv, values.cpu.begin() + (r + 1) * dmtp_kv,
                           ring_v.cpu.begin() + cell * dmtp_kv);
    }

    pos.cpu[0] = position;
    pos.upload();
    c.fill(queries); c.fill(keys); c.fill(values);
    BF ck((size_t) cap * dmtp_kv), cv(ck.cpu.size()), output(B * dmtp_q);
    c.fill(ck); c.fill(cv);
    Buffer<float> partial(B * heads * ((cap + B + tile_keys - 1) / tile_keys) * (dmtp_dim + 2));
    Buffer<float> mma_partial(attention_workspace(dmtp_dim, cap));
    for (bool full : {false, true}) {
        const int window = full ? position : W;
        measure(full ? "DMTP full attention" : "DMTP sliding attention",
                (size_t) 4 * (window + B) * dmtp_kv + 4 * B * dmtp_q, [&] {
            dmtp_attention(queries.gpu, keys.gpu, values.gpu, ck.gpu, cv.gpu, pos.gpu, cap, full,
                           partial.gpu, output.gpu, nullptr);
        });
        output.download();
        const auto original = output.cpu;
        measure(full ? "DMTP tensor full attention" : "DMTP tensor sliding attention",
                (size_t) 4 * (window + B) * dmtp_kv + 4 * B * dmtp_q, [&] {
            attention_mma(queries.gpu, keys.gpu, values.gpu, ck.gpu, cv.gpu, B, dmtp_dim, pos.gpu, cap, full,
                          mma_partial.gpu, output.gpu, nullptr);
        });
        std::vector<double> old(original.size());
        std::transform(original.begin(), original.end(), old.begin(), f32_from_bf16);
        c.compare("DMTP tensor attention against original GPU", output, old, 0.0005);
        double max_abs = 0, max_rel = 0, max_abs_old = 0;
        for (int r = 0; r < B; ++r) {
            const int context = full ? position : W - r;
            for (const int h : {0, 7, 8, 15}) {
                const size_t kh = (h / (heads / kv_heads)) * dmtp_dim;
                const size_t qh = (r * heads + h) * dmtp_dim;
                std::vector<double> scores(context + B);
                auto offset = [&](int i) {
                    const int cell = position - context + i;
                    if (i >= context) return (size_t) (i - context) * dmtp_kv + kh;
                    return (size_t) (full ? cell : cell % W) * dmtp_kv + kh;
                };
                for (int i = 0; i < context + B; ++i) {
                    const BF& key = i < context ? ck : keys;
                    double dot = 0;
                    for (int j = 0; j < dmtp_dim; ++j) dot += value(queries, qh + j) * value(key, offset(i) + j);
                    scores[i] = std::exp(dot / std::sqrt(dmtp_dim));
                }
                const double den = std::accumulate(scores.begin(), scores.end(), 0.0);
                for (int j = 0; j < dmtp_dim; j += 23) {
                    double sum = 0;
                    for (int i = 0; i < context + B; ++i)
                        sum += scores[i] * value(i < context ? cv : values, offset(i) + j);
                    const double expected = round_bf(sum / den);
                    const double error = std::abs(value(output, qh + j) - expected);
                    max_abs = std::max(error, max_abs);
                    max_rel = std::max(error / std::max(1e-4, std::abs(expected)), max_rel);
                    max_abs_old = std::max(std::abs(f32_from_bf16(original[qh + j]) - expected), max_abs_old);
                    c.ok &= error <= 0.0005;
                }
            }
        }
        std::printf("DMTP %s attention against CPU: max abs %.7g, max rel %.7g (original GPU max abs %.7g)\n",
                    full ? "full" : "sliding", max_abs, max_rel, max_abs_old);
    }

    BF gate(B * dmtp_q);
    c.fill(gate);
    std::vector<double> expected(output.cpu.size());
    for (size_t i = 0; i < expected.size(); ++i)
        expected[i] = round_bf(value(queries, i) * round_bf(1 / (1 + std::exp(-value(gate, i)))));
    measure("DMTP attention gate", 6 * output.cpu.size(), [&] { dmtp_gate(output.gpu, gate.gpu, nullptr); });
    check(cudaMemcpy(output.gpu, queries.gpu, output.cpu.size() * sizeof(uint16_t), cudaMemcpyDeviceToDevice));
    dmtp_gate(output.gpu, gate.gpu, nullptr);
    c.compare("DMTP attention gate against CPU", output, expected, 0.004);

    BF embedding(H), delta(H);
    c.fill(embedding); c.fill(delta);
    expected.resize(H);
    for (int i = 0; i < H; ++i) expected[i] = round_bf(value(embedding, i) + value(delta, i));
    measure("DMTP T1 residual add", 6 * H, [&] { dmtp_add_condition(embedding.gpu, delta.gpu, nullptr); });
    embedding.upload();
    dmtp_add_condition(embedding.gpu, delta.gpu, nullptr);
    c.compare("DMTP T1 residual add against CPU", embedding, expected, 0);

    Buffer<float> clipped(H);
    constexpr float limit = 0.2f;
    measure("DMTP clipped BF16 to FP32", 6 * H, [&] {
        dmtp_widen_clip(embedding.gpu, clipped.gpu, H, limit, nullptr);
    });
    clipped.download();
    for (int i = 0; i < H; ++i) c.ok &= clipped.cpu[i] == std::clamp((float) expected[i], -limit, limit);
}

void fused_quantization(Check& c) {
    for (const int width : {ff, dmtp_ff}) {
        BF gate(B * 2 * width), activated(B * width);
        Buffer<float> wide(B * width);
        const size_t bytes = qwada::kernels::native_q8_1_bytes(width, B);
        Buffer<uint8_t> original(bytes), fused(bytes);
        cudaStream_t s;
        check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        c.fill(gate);
        auto quantize = [&] {
            widen(activated.gpu, wide.gpu, B * width, s);
            qwada::kernels::native_quantize_q8_1(wide.gpu, original.gpu, width, B, s);
        };
        swiglu(gate.gpu, activated.gpu, B, s, width);
        measure("BF16 to Q8_1, original", bytes + 2ull * B * width, quantize, s);
        measure("BF16 to Q8_1, fused", bytes + 2ull * B * width, [&] {
            qwada::kernels::native_quantize_q8_1_bf16(activated.gpu, fused.gpu, width, B, s);
        }, s);
        original.download(); fused.download();
        c.ok &= original.cpu == fused.cpu;
        measure("SwiGLU to Q8_1, original", bytes + 4ull * B * width, [&] {
            swiglu(gate.gpu, activated.gpu, B, s, width);
            quantize();
        }, s);
        measure("SwiGLU to Q8_1, fused", bytes + 4ull * B * width, [&] {
            qwada::kernels::native_swiglu_quantize_q8_1_bf16(gate.gpu, fused.gpu, width, B, s);
        }, s);
        fused.download();
        c.ok &= original.cpu == fused.cpu;
        check(cudaStreamDestroy(s));
    }
}

void fused_dmtp_inputs(Check& c) {
    BF emb(B * H), conditioned(B * H), condition(H), coeff(B * conv_coeffs), filter(4 * H), convolved(B * H);
    Buffer<float> plain(B * H), original(B * hc * H), fused(B * hc * H);
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    c.fill(emb); c.fill(condition); c.fill(coeff); c.fill(filter);
    measure("DMTP condition and stack, original", (size_t) B * H * (2 + 4 * hc), [&] {
        check(cudaMemcpyAsync(conditioned.gpu, emb.gpu, B * H * sizeof(uint16_t), cudaMemcpyDeviceToDevice, s));
        dmtp_add_condition(conditioned.gpu + H, condition.gpu, s);
        widen(conditioned.gpu, plain.gpu, B * H, s);
        for (int row = 0; row < B; ++row)
            for (int branch = 0; branch < hc; ++branch)
                check(cudaMemcpyAsync(original.gpu + (row * hc + branch) * H, plain.gpu + row * H,
                                      H * sizeof(float), cudaMemcpyDeviceToDevice, s));
    }, s);
    measure("DMTP condition and stack, fused", (size_t) B * H * (2 + 4 * hc), [&] {
        dmtp_condition_stack(emb.gpu, condition.gpu, fused.gpu, s);
    }, s);
    original.download(); fused.download();
    c.ok &= original.cpu == fused.cpu;
    for (int i = 0; i < B * hc * H; ++i) {
        const int col = i % H, row = i / (hc * H);
        const double expected = value(emb, row * H + col) + (row == 1 ? value(condition, col) : 0.0);
        c.ok &= fused.cpu[i] == round_bf(expected);
    }
    for (const float clip : {0.0f, 0.2f}) {
        const size_t bytes = 6ull * B * H + 2ull * (4 * H + B * conv_coeffs);
        measure("DMTP convolution writeback, original", bytes, [&] {
            conv(emb.gpu, coeff.gpu, filter.gpu, convolved.gpu, B, true, nullptr, s);
            if (clip > 0) dmtp_widen_clip(convolved.gpu, original.gpu, B * H, clip, s);
            else widen(convolved.gpu, original.gpu, B * H, s);
        }, s);
        measure("DMTP convolution writeback, fused", bytes, [&] {
            conv_post_f32(emb.gpu, coeff.gpu, filter.gpu, fused.gpu, B, clip, s);
        }, s);
        original.download(); fused.download();
        c.ok &= std::equal(original.cpu.begin(), original.cpu.begin() + B * H, fused.cpu.begin());
        double max_abs = 0, max_rel = 0;
        for (int i = 0; i < B * H; ++i) {
            const int row = i / H, col = i % H, coeff0 = row * conv_coeffs + 2 * conv_groups + col / 16;
            double expected = (value(filter, 2 * H + col) + value(coeff, coeff0)) * value(emb, i);
            if (row > 0) expected += (value(filter, 3 * H + col) + value(coeff, coeff0 + conv_groups)) * value(emb, i - H);
            expected = round_bf(expected);
            if (clip > 0) expected = std::clamp(expected, -(double) clip, (double) clip);
            const double error = std::abs(fused.cpu[i] - expected);
            max_abs = std::max(max_abs, error);
            max_rel = std::max(max_rel, error / std::max(1e-4, std::abs(expected)));
            c.ok &= error <= 0.008;
        }
        std::printf("DMTP convolution writeback against CPU: max abs %.7g, max rel %.7g\n", max_abs, max_rel);
    }
    check(cudaStreamDestroy(s));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--exclusive-cuda" && !qwada::test::claim_cuda()) return 1;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    Check c;
    pointwise(c);
    projection(c);
    quantized_projection(c, "Q4_K projection, gate_up geometry", 2 * ff, H);
    quantized_projection(c, "Q4_K projection, down geometry", H, ff);
    quantized_projection(c, "DMTP Q4_K context projection", H, taps * H);
    quantized_projection(c, "DMTP Q4_K attention QKV", dmtp_q + 2 * dmtp_kv, H);
    quantized_projection(c, "DMTP Q4_K FFN gate/up", 2 * dmtp_ff, H);
    dmtp_prompt_projection(c, H, taps * H, 0xb8516e92d5fd2c81ull);
    dmtp_prompt_projection(c, 2 * dmtp_kv, H, 0x75880a3587e7912full);
    quantized_projection(c, "DMTP Q4_K FFN down", H, dmtp_ff);
    rotary_attention(c, false);
    selector(c, false);
    mapped_selector(c);
    candidates(c);
    draft_vocabulary_head(c, a3b.width);
    draft_vocabulary_head(c, flash.width);
    draft_q4_rows(c, H, {conv_coeffs, 2 * dmtp_kv, dmtp_q, dmtp_q + 2 * dmtp_kv, 2 * ff - 1, 2 * ff},
                  0x58c21b3d84090e52ull);
    draft_q4_rows(c, dmtp_ff, {H}, 0x084ac3093843cd94ull);
    draft_q4_rows(c, dmtp_q, {H}, 0xdd6a7f90c091b87full);
    dmtp_parity(c);
    bf16_hc_read<qwada::models::qwen4exp::kFlashShape>(c);
    bf16_hc_read<qwada::models::qwen4exp::kA3bShape>(c);
    fused_quantization(c);
    fused_dmtp_inputs(c);
    context_projection(c);
    prompt_projection(c, H, taps * H, 0x41169b3c2d34944full);
    prompt_projection(c, 2 * kv, H, 0xbf00c7b3e99eaa95ull);
    prompt_projection(c, flash.width, taps * flash.width, 0x7b3f3e6db31cb16bull);
    // Keep the seeded fixtures above stable when adding new geometries.
    for (const int width : {ff, flash.intermediate}) {
        BF gate(B * 2 * width), reference(B * width), result(B * width);
        c.fill(gate);
        swiglu(gate.gpu, reference.gpu, B, nullptr, width);
        measure("BF16 draft SwiGLU", B * 6 * width, [&] { swiglu(gate.gpu, result.gpu, B, width, nullptr); });
        reference.download();
        result.download();
        const bool same = result.cpu == reference.cpu;
        std::printf("BF16 draft SwiGLU width %d matches reference: %s\n", width, same ? "yes" : "no");
        c.ok &= same;
    }
    flash_capture(c);
    quantized_projection(c, "Flash-Next Q4_K context projection", flash.width, taps * flash.width);
    quantized_projection(c, "Flash-Next Q4_K FFN down", flash.width, flash.intermediate);
    rotary_attention(c, true);
    selector(c, true);
    draft_q4_rows(c, ff, {H - 1, H}, 0x18a24c5703b5fd1full);
    draft_q4_rows(c, flash.width, {2 * flash.intermediate - 1, 2 * flash.intermediate}, 0x8bb543255b0466b0ull);
    draft_q4_rows(c, flash.intermediate, {flash.width - 1, flash.width}, 0x14ee212ff6c22570ull);
    draft_q4_rows(c, taps * H, {H - 1, H}, 0x28f72d4ad4305582ull);
    return c.ok ? 0 : 1;
}
