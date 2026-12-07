#include "../../../../src/models/qwen4exp/decode/dflash2_kernels.hpp"
#include "qwada/kernels/bf16_bits.hpp"
#include "qwada/kernels/elementwise.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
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
void measure(const char* label, size_t bytes, const Launch& launch) {
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    launch();
    check(cudaEventRecord(start));
    constexpr int repeats = 30;
    for (int i = 0; i < repeats; ++i) launch();
    check(cudaEventRecord(end));
    check(cudaEventSynchronize(end));
    float ms;
    check(cudaEventElapsedTime(&ms, start, end));
    const double us = 1000.0 * ms / repeats;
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
        auto launch = [&] { conv(input.gpu, delta.gpu, base.gpu, result.gpu, post, result.gpu, nullptr); };
        measure(post ? "convolution + residual" : "convolution", 2 * (2 * B * H + B * conv_coeffs + 2 * H), launch);
        if (post) { result.cpu = input.cpu; result.upload(); }
        launch();
        for (int i = 0; i < B * H; ++i) {
            const int row = i / H, col = i % H;
            const int d = row * conv_coeffs + (post ? 2 * conv_groups : 0) + col / 16;
            const int k = (post ? 2 * H : 0) + col;
            double sum = (value(base, k) + value(delta, d)) * value(input, i);
            if (row > 0) sum += (value(base, k + H) + value(delta, d + conv_groups)) * value(input, i - H);
            expected[i] = post ? value(input, i) + round_bf(sum) : sum;
        }
        c.compare(post ? "convolution + residual" : "convolution", result, expected);
    }

    BF gate(B * 2 * ff), activated(B * ff);
    c.fill(gate);
    measure("SwiGLU", B * 3 * ff * 2, [&] { swiglu(gate.gpu, activated.gpu, nullptr); });
    expected.resize(B * ff);
    for (int i = 0; i < B * ff; ++i) {
        const int offset = (i / ff) * 2 * ff + i % ff;
        const double x = value(gate, offset);
        expected[i] = x * value(gate, offset + ff) / (1 + std::exp(-x));
    }
    c.compare("SwiGLU", activated, expected);
}

void rotary_attention(Check& c) {
    BF src(B * (H + 2 * kv)), q(B * H), k(B * kv), v(B * kv), wq(dim), wk(dim);
    BF ck(W * kv), cv(W * kv), answer(B * H);
    Buffer<float> partial(B * heads * tiles * (dim + 2));
    c.fill(src); c.fill(wq); c.fill(wk); c.fill(ck); c.fill(cv);
    for (const int pos : {0, W + 193}) {
        I64 device_pos(1);
        device_pos.cpu[0] = pos;
        device_pos.upload();
        auto rotary = [&] { qkv(src.gpu, wq.gpu, wk.gpu, q.gpu, k.gpu, v.gpu, B, pos, nullptr); };
        auto rotary_dev = [&] { qkv_dev(src.gpu, wq.gpu, wk.gpu, q.gpu, k.gpu, v.gpu, B, device_pos.gpu, nullptr); };
        auto attend = [&] { attention(q.gpu, k.gpu, v.gpu, ck.gpu, cv.gpu, pos, partial.gpu, answer.gpu, nullptr); };
        auto attend_dev = [&] { attention_dev(q.gpu, k.gpu, v.gpu, ck.gpu, cv.gpu, device_pos.gpu, partial.gpu,
                                             answer.gpu, nullptr); };
        if (pos > 0) {
            measure("QKV RMS norm + RoPE", 4 * B * (H + 2 * kv), rotary);
            measure("QKV RoPE, device pos", 4 * B * (H + 2 * kv), rotary_dev);
        }
        rotary();
        std::vector<double> query(B * H), keys(B * kv), values(B * kv), expected(B * H);
        for (int r = 0; r < B; ++r) {
            for (int h = 0; h < heads + kv_heads; ++h) {
                const int offset = r * (H + 2 * kv) + h * dim;
                const bool is_query = h < heads;
                const BF& weights = is_query ? wq : wk;
                auto* dst = is_query ? query.data() + r * H + h * dim : keys.data() + r * kv + (h - heads) * dim;
                double sum = 0;
                for (int i = 0; i < dim; ++i) sum += std::pow(value(src, offset + i), 2);
                const double scale = 1 / std::sqrt(sum / dim + 1e-6);
                for (int i = 0; i < dim / 2; ++i) {
                    const int j = i + dim / 2;
                    const double theta = (pos + r) * std::pow(1e7, -2.0 * i / dim);
                    const double a = round_bf(value(src, offset + i) * value(weights, i) * scale);
                    const double b = round_bf(value(src, offset + j) * value(weights, j) * scale);
                    dst[i] = a * std::cos(theta) - b * std::sin(theta);
                    dst[j] = b * std::cos(theta) + a * std::sin(theta);
                }
            }
            for (int i = 0; i < kv; ++i) values[r * kv + i] = value(src, r * (H + 2 * kv) + H + kv + i);
        }
        c.compare("query RMS norm + RoPE", q, query);
        c.compare("key RMS norm + RoPE", k, keys);
        c.compare("value copy", v, values, 0);
        rotary_dev();
        c.compare("query RMS norm + RoPE (device pos)", q, query);
        c.compare("key RMS norm + RoPE (device pos)", k, keys);
        c.compare("value copy (device pos)", v, values, 0);

        BF ctx_input(B * 2 * kv), ctx_k(W * kv), ctx_v(W * kv);
        for (int r = 0; r < B; ++r)
            std::copy_n(src.cpu.data() + r * (H + 2 * kv) + H, 2 * kv, ctx_input.cpu.data() + r * 2 * kv);
        ctx_input.upload();
        qkv(ctx_input.gpu, nullptr, wk.gpu, nullptr, ctx_k.gpu, ctx_v.gpu, B, pos, nullptr);
        ctx_k.download(); ctx_v.download();
        for (int r = 0; r < B; ++r) for (int i = 0; i < kv; ++i) {
            const int slot = ((pos + r) % W) * kv + i;
            c.ok &= ctx_k.cpu[slot] == k.cpu[r * kv + i] && ctx_v.cpu[slot] == v.cpu[r * kv + i];
        }

        if (pos > 0) {
            measure("sliding attention", 4ull * W * kv + 4 * B * H, attend);
            measure("sliding attention, fixed tiles + device pos", 4ull * W * kv + 4 * B * H, attend_dev);
        }
        attend();
        for (int r = 0; r < B; ++r) for (int h = 0; h < heads; ++h) {
            const int output = r * H + h * dim;
            const int kh = h / (heads / kv_heads);
            double sum = 0;
            for (int at = std::max(0, pos + r - W + 1); at <= pos + r; ++at) {
                const int src_row = at < pos ? at % W : at - pos;
                const int offset = src_row * kv + kh * dim;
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
        attend_dev();
        c.compare("sliding attention (fixed tiles, device pos)", answer, expected, 0.003);
    }
}

void selector(Check& c) {
    constexpr int count = B - 1, anchor = top_k;
    BF input(count * rank), pred((top_k + 1) * rank), succ(top_k * rank);
    Buffer<float> logits(count * vocab);
    Buffer<int> candidates(count * top_k), out(count);
    c.fill(input); c.fill(pred); c.fill(succ);
    for (int row = 0; row < count; ++row) for (int j = 0; j < top_k; ++j) {
        logits.cpu[row * vocab + j] = j / 10.0f;
        candidates.cpu[row * top_k + j] = j;
    }
    logits.upload(); candidates.upload();
    I32 device_anchor(1);
    device_anchor.cpu[0] = anchor;
    device_anchor.upload();
    auto launch = [&] { select(logits.gpu, candidates.gpu, input.gpu, pred.gpu, succ.gpu, anchor, count, out.gpu, nullptr); };
    auto launch_dev = [&] { select_dev(logits.gpu, candidates.gpu, input.gpu, pred.gpu, succ.gpu, device_anchor.gpu,
                                       count, out.gpu, nullptr); };
    measure("selector", 2 * count * (2 + top_k) * rank + 8 * count * top_k, launch);
    measure("selector, device anchor", 2 * count * (2 + top_k) * rank + 8 * count * top_k, launch_dev);
    launch();
    out.download();
    std::vector<int> expected(count);
    int prev = anchor;
    for (int row = 0; row < count; ++row) {
        int best = 0;
        double score = -std::numeric_limits<double>::infinity();
        for (int j = 0; j < top_k; ++j) {
            double s = logits.cpu[row * vocab + j];
            for (int d = 0; d < rank; ++d)
                s += value(input, row * rank + d) * value(pred, prev * rank + d) * value(succ, j * rank + d);
            if (s > score) { best = j; score = s; }
        }
        expected[row] = best;
        c.ok &= out.cpu[row] == best;
        prev = best;
    }
    launch_dev();
    out.download();
    for (int row = 0; row < count; ++row) c.ok &= out.cpu[row] == expected[row];
    std::printf("selector: %s\n", c.ok ? "matches CPU" : "parity failure");
}

void projection(Check& c) {
    constexpr int rows = 8, n = 256, in = 128;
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

    auto benchmark = [&](const char* label, int n, int in) {
        BF weight_big((size_t) n * in), x_big(rows * in), y_big(rows * n);
        c.fill(weight_big); c.fill(x_big);
        measure(label, 2 * ((size_t) n * in + rows * in + rows * n), [&] {
            project(weight_big.gpu, x_big.gpu, y_big.gpu, rows, n, in, nullptr);
        });
    };
    benchmark("skinny projection, gate_up geometry", 2 * ff, H);
    benchmark("skinny projection, down geometry", H, ff);
    benchmark("skinny projection, qkv geometry", H + 2 * kv, H);
    benchmark("skinny projection, out geometry", H, H);
    benchmark("skinny projection, conv geometry", conv_coeffs, H);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    Check c;
    pointwise(c);
    projection(c);
    rotary_attention(c);
    selector(c);
    return c.ok ? 0 : 1;
}
