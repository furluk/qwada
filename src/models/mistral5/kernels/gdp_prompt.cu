// src/models/mistral5/kernels/gdp_prompt.cu - the DeltaProduct's recurrence over a prompt chunk's rows: each row's inner
// products first, then the rows in order with one reduction a row. The recurrence is Basalt's; a row's inputs reach shared
// memory a few rows ahead.
#include "qwada/models/mistral5/kernels.hpp"

#include "launch.cuh"

namespace qwada::models::mistral5 {
namespace {

constexpr int kBlkWarps = 4, kWarpRows = 4, kBlkRows = kBlkWarps * kWarpRows;   // value rows of a block
constexpr int kAhead = 8;                                                       // rows staged at once
static_assert(kGdpV % kBlkRows == 0 && kGdpK == 128, "a head's value rows over whole blocks");

template <int N>
constexpr int kGram = N * (N - 1) / 2 + N;   // inner products of a row

// A warp per (row, head): the products k_a . k_b (a < b), then k_j . q, beside the decay and the betas.
template <int N>
__global__ void __launch_bounds__(256) gram_kernel(const float* __restrict__ conv, float* __restrict__ ab, int64_t ld_ab, int heads) {
    constexpr int G = kGram<N>;
    const int lane = threadIdx.x & 31, r = blockIdx.y, h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (h >= heads) return;
    const int qc = heads * kGdpK;
    const float* c = conv + (size_t) r * (qc + heads * N * kGdpK + heads * N * kGdpV);
    float q[4], k[N][4], x[G] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = c[(size_t) h * kGdpK + lane + 32 * i];
#pragma unroll
    for (int j = 0; j < N; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) k[j][i] = c[qc + ((size_t) h * N + j) * kGdpK + lane + 32 * i];
    int g = 0;
#pragma unroll
    for (int a = 0; a < N; ++a)
#pragma unroll
        for (int b = a + 1; b < N; ++b, ++g)
#pragma unroll
            for (int i = 0; i < 4; ++i) x[g] += k[a][i] * k[b][i];
#pragma unroll
    for (int j = 0; j < N; ++j, ++g)
#pragma unroll
        for (int i = 0; i < 4; ++i) x[g] += k[j][i] * q[i];
#pragma unroll
    for (int o = 16; o; o >>= 1)
#pragma unroll
        for (int i = 0; i < G; ++i) x[i] += __shfl_xor_sync(0xffffffffu, x[i], o);
    if (lane >= kGdpRec) return;
    const float* row = ab + (size_t) r * ld_ab;
    float v = lane == 0 ? row[h] : lane <= N ? row[heads + h * N + lane - 1] : 0.0f;
#pragma unroll
    for (int i = 0; i < G; ++i) v = lane == 1 + N + i ? x[i] : v;
    ab[(size_t) r * ld_ab + (size_t) heads * (1 + N) + (size_t) h * kGdpRec + lane] = v;
}

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((uint32_t) __cvta_generic_to_shared(dst)), "l"(src));
}

// 16 value rows of a head: a warp holds four, each spread over 8 lanes of 16 values. A row's dots with q and every k are
// reduced together from the state before the row; the steps' coupling comes from the inner products.
template <int N>
__global__ void __launch_bounds__(kBlkWarps * 32) scan_kernel(const float* __restrict__ conv, const float* __restrict__ ab,
                                                              int64_t ld_ab, const float* __restrict__ state,
                                                              float* __restrict__ state_out, int rows, int heads,
                                                              float* __restrict__ out) {
    constexpr int kRec = kGdpK * (1 + N), kVal = kRec + kGdpRec, kRow = kVal + N * kBlkRows;   // floats of a staged row
    __shared__ __align__(16) float stage[kAhead * kRow];
    const int tid = threadIdx.x, lane = tid & 31, part = lane & 7, vl = (tid >> 5) * kWarpRows + (lane >> 3);
    const int h = blockIdx.x / (kGdpV / kBlkRows), v0 = blockIdx.x % (kGdpV / kBlkRows) * kBlkRows;
    const int qc = heads * kGdpK, kc = heads * N * kGdpK, cols = qc + kc + heads * N * kGdpV;
    const auto load = [&](int r) {
        if (r < rows) {
            float* dst = stage + (r % kAhead) * kRow;
            const float* c = conv + (size_t) r * cols;
            for (int i = tid; i < kRow / 4; i += kBlkWarps * 32) {
                const int f = 4 * i;   // the first float of the 16 bytes
                const float* src = f < kGdpK ? c + (size_t) h * kGdpK + f
                                   : f < kRec ? c + qc + (size_t) h * N * kGdpK + (f - kGdpK)
                                   : f < kVal ? ab + (size_t) r * ld_ab + (size_t) heads * (1 + N) + (size_t) h * kGdpRec + (f - kRec)
                                              : c + qc + kc + ((size_t) h * N + (f - kVal) / kBlkRows) * kGdpV + v0 + (f - kVal) % kBlkRows;
                cp16(dst + f, src);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    const float* from = state + ((size_t) h * kGdpV + v0 + vl) * kGdpK;
    float* to = state_out + ((size_t) h * kGdpV + v0 + vl) * kGdpK;
    float s[16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 t = reinterpret_cast<const float4*>(from)[c * 8 + part];
        s[4 * c] = t.x, s[4 * c + 1] = t.y, s[4 * c + 2] = t.z, s[4 * c + 3] = t.w;
    }
    const float scale = 1.0f / sqrtf((float) kGdpK);
    for (int r = 0; r < kAhead - 1; ++r) load(r);
    for (int r = 0; r < rows; ++r) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(kAhead - 2) : "memory");
        __syncthreads();
        load(r + kAhead - 1);   // over the row before, which every thread is done with
        const float* row = stage + (r % kAhead) * kRow;
        float x[N + 1];
#pragma unroll
        for (int j = 0; j <= N; ++j) {   // the k's, then q
            const float4* k = reinterpret_cast<const float4*>(row + (j == N ? 0 : 1 + j) * kGdpK) + part;
            float a = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 t = k[c * 8];
                a += s[4 * c] * t.x + s[4 * c + 1] * t.y + s[4 * c + 2] * t.z + s[4 * c + 3] * t.w;
            }
            x[j] = a;
        }
#pragma unroll
        for (int o = 4; o; o >>= 1)
#pragma unroll
            for (int j = 0; j <= N; ++j) x[j] += __shfl_xor_sync(0xffffffffu, x[j], o);
        const float* rec = row + kRec;
        const float decay = rec[0];
        float d[N], y = decay * x[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = decay * x[j];
#pragma unroll
            for (int i = 0; i < j; ++i) sk += d[i] * rec[1 + N + i * (2 * N - i - 1) / 2 + (j - i - 1)];
            d[j] = rec[1 + j] * (row[kVal + j * kBlkRows + vl] - sk);
            y += d[j] * rec[1 + N + N * (N - 1) / 2 + j];
        }
        if (part == 0) out[((size_t) r * heads + h) * kGdpV + v0 + vl] = y * scale;
#pragma unroll
        for (int i = 0; i < 16; ++i) s[i] *= decay;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const float4* k = reinterpret_cast<const float4*>(row + (1 + j) * kGdpK) + part;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 t = k[c * 8];
                s[4 * c] += d[j] * t.x, s[4 * c + 1] += d[j] * t.y, s[4 * c + 2] += d[j] * t.z, s[4 * c + 3] += d[j] * t.w;
            }
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c)
        reinterpret_cast<float4*>(to)[c * 8 + part] = make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
}

template <int N>
void run(const float* conv, float* ab, int64_t ld_ab, const float* state, float* state_out, int rows, const GdpShape& s, float* out,
         cudaStream_t st) {
    static_assert(1 + N + kGram<N> <= kGdpRec, "a row's record");
    launch(gram_kernel<N>, dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows), dim3(256), 0, st, conv, ab, ld_ab, s.heads);
    launch(scan_kernel<N>, dim3((unsigned) (s.heads * (kGdpV / kBlkRows))), dim3(kBlkWarps * 32), 0, st, conv, ab, ld_ab, state,
           state_out, rows, s.heads, out);
}

}  // namespace

void gdp_scan_prompt(const float* conv, float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
                     const GdpShape& s, float* out, void* stream) {
    if (rows <= 0) return;
    if (ld_ab < gdp_prompt_ab_cols(s) || ld_ab % 4 || rows > 65535) throw std::runtime_error("mistral5 gdp_scan_prompt: rows of ab");
    const auto st = (cudaStream_t) stream;
    switch (s.n) {
        case 2: run<2>(conv, ab, ld_ab, state, state_out, rows, s, out, st); break;
        case 3: run<3>(conv, ab, ld_ab, state, state_out, rows, s, out, st); break;
        case 4: run<4>(conv, ab, ld_ab, state, state_out, rows, s, out, st); break;
        default: throw std::runtime_error("mistral5 gdp_scan_prompt: 2 to 4 Householder steps");
    }
    check("gdp_scan_prompt");
}

}  // namespace qwada::models::mistral5
