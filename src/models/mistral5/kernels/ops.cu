// src/models/mistral5/kernels/ops.cu - the wide residual, the glue between the products and the gated DeltaProduct
// (qwada/models/mistral5/kernels.hpp). A block per row (or per row and head), its sums in a fixed order, so a row's bits
// do not depend on the rows beside it.
#include "qwada/models/mistral5/kernels.hpp"

#include <cuda_pipeline.h>
#include "launch.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>

#include <stdexcept>
#include <string>
#include <type_traits>

namespace qwada::models::mistral5 {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The block's sum of v (every thread gets it), in a fixed order.
__device__ float block_sum(float v) {
    __shared__ float part[kThreads / 32];
    __shared__ float total;
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < kThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// The table may sit in host memory (a read there is one round trip over the bus), so a thread issues all its row's loads
// before its first store, kUnroll values at a time.
__global__ void __launch_bounds__(kThreads) embed_streams_kernel(const uint16_t* __restrict__ table, const int32_t* __restrict__ tokens,
                                                                  int width, int copies, float* __restrict__ out) {
    constexpr int kUnroll = 12;
    const int r = blockIdx.x;
    const uint16_t* row = table + (size_t) tokens[r] * width;
    float* o = out + (size_t) r * copies * width;
    for (int base = 0; base < width; base += kThreads * kUnroll) {
        uint16_t b[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int i = base + u * kThreads + threadIdx.x;
            b[u] = i < width ? row[i] : (uint16_t) 0;
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int i = base + u * kThreads + threadIdx.x;
            if (i < width) {
                const float v = __uint_as_float((uint32_t) b[u] << 16);
                for (int s = 0; s < copies; ++s) o[(size_t) s * width + i] = v;
            }
        }
    }
}

__global__ void add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = a[i] + b[i];
}

__global__ void replicate_kernel(const float* __restrict__ x, int width, float* __restrict__ streams) {
    const float* a = x + (size_t) blockIdx.x * width;
    float* b = streams + ((size_t) blockIdx.x * kStreams + blockIdx.y) * width;
    for (int j = threadIdx.x; j < width; j += blockDim.x) b[j] = a[j];
}

__global__ void copy_rows_kernel(const float* __restrict__ src, const int32_t* __restrict__ from, float* __restrict__ dst,
                                 const int32_t* __restrict__ to, int width) {
    const int i = blockIdx.x;
    if (to && to[i] < 0) return;
    const float4* a = reinterpret_cast<const float4*>(src + (size_t) (from ? from[i] : i) * width);
    float4* b = reinterpret_cast<float4*>(dst + (size_t) (to ? to[i] : i) * width);
    for (int j = threadIdx.x; j < width / 4; j += blockDim.x) b[j] = a[j];
}

constexpr int kMaxLatent = 1024;
constexpr int kMaxSlots = 16;   // latent_combine's slots a row at most

__global__ void __launch_bounds__(kThreads) latent_combine_kernel(const float* __restrict__ e, const float* __restrict__ w,
                                                                   int k, int width, const float* __restrict__ norm,
                                                                   float eps, float* __restrict__ out, Halves halves) {
    const int r = blockIdx.x;
    float o[kMaxLatent / kThreads];
    // the slots' loads unrolled (k <= kMaxSlots), so they are in flight together; the sum keeps its slot order
    float wj[kMaxSlots];
#pragma unroll
    for (int j = 0; j < kMaxSlots; ++j) wj[j] = j < k ? w[(size_t) r * k + j] : 0.f;
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        float ev[kMaxSlots];
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j) ev[j] = j < k ? e[((size_t) r * k + j) * width + i] : 0.f;
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j)
            if (j < k) v += wj[j] * ev[j];
        o[i / kThreads] = v;
        ss += v * v;
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const float v = o[i / kThreads] * inv * norm[i];
        if (out) out[(size_t) r * width + i] = v;
        if (halves.hi) put_halves(v, halves, (size_t) r * width + i);
    }
}

__global__ void __launch_bounds__(kThreads) mtp_concat_kernel(const float* __restrict__ e, const float* __restrict__ h,
                                                               const float* __restrict__ we, const float* __restrict__ wh,
                                                               float eps, int width, float* __restrict__ out,
                                                               const int32_t* __restrict__ from) {
    const int r = blockIdx.x;
    const float* er = e + (size_t) r * width;
    const float* hr = h + (size_t) (from ? from[r] : r) * width;
    float se = 0.f, sh = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        se += er[i] * er[i];
        sh += hr[i] * hr[i];
    }
    const float ie = 1.0f / sqrtf(block_sum(se) / (float) width + eps);
    const float ih = 1.0f / sqrtf(block_sum(sh) / (float) width + eps);
    float* o = out + (size_t) r * 2 * width;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        o[i] = er[i] * ie * we[i];
        o[width + i] = hr[i] * ih * wh[i];
    }
}

// ---- the DeltaProduct

// Thread per channel: a layer's last taps - 1 inputs after `rows` more rows (before the call: the state's).
__device__ __forceinline__ void conv_commit(const float* __restrict__ src, int64_t ld, float* __restrict__ st, int rows, int cols,
                                            int taps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float keep[8];
    const int n = taps - 1;
    for (int i = 0; i < n; ++i) {   // the inputs at rows - n + i (before the call: the state's)
        const int t = rows - n + i;
        keep[i] = t >= 0 ? src[(size_t) t * ld + c] : st[(size_t) (n + t) * cols + c];
    }
    for (int i = 0; i < n; ++i) st[(size_t) i * cols + c] = keep[i];
}
__global__ void gdp_conv_commit_kernel(const float* __restrict__ in, int64_t ld, int64_t in_stride, float* __restrict__ state,
                                       int64_t state_stride, int rows, int cols, int taps) {
    conv_commit(in + (size_t) blockIdx.y * in_stride, ld, state + (size_t) blockIdx.y * state_stride, rows, cols, taps);
}

// A row's convolution and its scan inputs (`before` rows of its conversation come before it in the call; `rec` its row in the
// outputs): a block a 128-column vector of the row (its channels' convolution and SiLU; each
// head's q and each step's k then L2-normed by a warp, 4 values a lane), the row's last block its decays and betas.
constexpr int kMaxTaps = 9;   // gdp_conv's taps at most

// The block's channels' taps (vector `vec`, thread t its column).
__device__ __forceinline__ void conv_taps(const float* __restrict__ w, int cols, int taps, int vec, float (&wt)[kMaxTaps]) {
    const int c = vec * kGdpK + threadIdx.x;
#pragma unroll
    for (int j = 0; j < kMaxTaps; ++j) wt[j] = j < taps && c < cols ? w[(size_t) c * taps + j] : 0.f;
}

// The 128 threads' decays and betas of a row: abo from abr, which may be the same.
__device__ __forceinline__ void gdp_rates_row(const float* abr, float* abo, const float* __restrict__ a_log,
                                              const float* __restrict__ dt_bias, int heads, int n) {
    for (int i = threadIdx.x; i < heads * (1 + n); i += kGdpK) {
        const float x = abr[i];
        abo[i] = i < heads ? expf(-expf(a_log[i]) * softplusf(x + dt_bias[i])) : 1.0f / (1.0f + expf(-x));
    }
}
__global__ void gdp_rates_kernel(float* ab, int64_t ld, const float* __restrict__ a_log, const float* __restrict__ dt_bias, int heads, int n) {
    float* const row = ab + (size_t) blockIdx.x * ld;
    gdp_rates_row(row, row, a_log, dt_bias, heads, n);
}

__device__ __forceinline__ void conv_prep_row(const float* __restrict__ proj, int64_t ld, const float (&wt)[kMaxTaps],
                                              const float* __restrict__ state, int cols, int taps, float* __restrict__ out,
                                              float* __restrict__ in_copy, const float* ab, float* ab_out, int64_t ld_ab,
                                              const float* __restrict__ a_log, const float* __restrict__ dt_bias, int heads,
                                              int n, int r, int before, int rec, int vec, float* v) {
    const int t = threadIdx.x;
    const int nvec = cols / kGdpK;
    if (vec == nvec) {   // the decay and the betas
        gdp_rates_row(ab + (size_t) r * ld_ab, ab_out + (size_t) rec * ld_ab, a_log, dt_bias, heads, n);
        return;
    }
    const int c = vec * kGdpK + t;
    float acc = 0.f;
    for (int j = 0; j < taps; ++j) {
        const int tt = before - (taps - 1) + j;
        const float x = tt >= 0 ? proj[(size_t) (r - before + tt) * ld + c] : state[(size_t) (taps - 1 + tt) * cols + c];
        acc += wt[j] * x;
        if (in_copy && j == taps - 1) in_copy[(size_t) rec * cols + c] = x;
    }
    float y = acc / (1.0f + expf(-acc));
    if (vec < heads * (1 + n)) {   // q of each head, then k of each (head, step): L2-normed
        v[t] = y;
        __syncthreads();
        if (t < 32) {
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) ss += v[t + 32 * i] * v[t + 32 * i];
            ss = warp_sum(ss);
            if (t == 0) v[0] = 1.0f / sqrtf(ss + 1e-6f);   // after every lane has read v
        }
        __syncthreads();
        y = y * v[0];
    }
    out[(size_t) rec * cols + c] = y;
}

__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_kernel(const float* __restrict__ proj, int64_t ld,
                                                              const float* __restrict__ w, const float* __restrict__ state,
                                                              int cols, int taps, float* __restrict__ out,
                                                              float* __restrict__ in_copy, const float* ab, float* ab_out,
                                                              int64_t ld_ab, const float* __restrict__ a_log,
                                                              const float* __restrict__ dt_bias, int heads, int n,
                                                              const int32_t* __restrict__ at, int64_t stride) {
    float wt[kMaxTaps];
    conv_taps(w, cols, taps, blockIdx.x, wt);
    __shared__ float v[kGdpK];
    const int r = blockIdx.y, rec = at ? at[r] : r;
    const float* st = at ? state + (size_t) (rec / kRows) * stride : state;
    conv_prep_row(proj, ld, wt, st, cols, taps, out, in_copy, ab, ab_out, ld_ab, a_log, dt_bias, heads, n, r, at ? rec % kRows : r, rec,
                  blockIdx.x, v);
}

// The inputs of one row for one (head, value row) warp, in registers.
template <int N>
struct ScanRow {
    float k[N][4], q[4], v[N], beta[N], decay;
};

template <int N>
__device__ __forceinline__ void scan_load(ScanRow<N>& x, const float* __restrict__ cr, const float* __restrict__ abr, int heads,
                                          int h, int v, int lane) {
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
#pragma unroll
    for (int i = 0; i < 4; ++i) x.q[i] = cr[(size_t) h * kGdpK + lane + 32 * i];
#pragma unroll
    for (int j = 0; j < N; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) x.k[j][i] = cr[qc + ((size_t) h * N + j) * kGdpK + lane + 32 * i];
        x.v[j] = cr[qc + kc + ((size_t) h * N + j) * kGdpV + v];
        x.beta[j] = abr[heads + h * N + j];
    }
    x.decay = abr[h];
}

// A warp per (head, value row): the row of the state in registers (4 values a lane), the rows of the call in order, the
// next row's inputs loaded while this one runs.
constexpr int kScanWarps = 8;
template <int N>
__device__ __forceinline__ void scan_rows(const float* __restrict__ conv, const float* __restrict__ ab, int64_t ld_ab,
                                          const float* __restrict__ state, float* __restrict__ state_out, int rows, int heads,
                                          float* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * kScanWarps + (threadIdx.x >> 5);   // head * kGdpV + v
    if (gw >= heads * kGdpV) return;
    const int h = gw / kGdpV, v = gw % kGdpV;
    const int cols = heads * kGdpK + heads * N * kGdpK + heads * N * kGdpV;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = srow[lane + 32 * i];
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    ScanRow<N> cur, nxt;
    scan_load<N>(cur, conv, ab, heads, h, v, lane);
    for (int r = 0; r < rows; ++r) {
        if (r + 1 < rows) scan_load<N>(nxt, conv + (size_t) (r + 1) * cols, ab + (size_t) (r + 1) * ld_ab, heads, h, v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] *= cur.decay;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) sk += s[i] * cur.k[j][i];
            sk = warp_sum(sk);
            const float d = cur.beta[j] * (cur.v[j] - sk);
#pragma unroll
            for (int i = 0; i < 4; ++i) s[i] += d * cur.k[j][i];
        }
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) o += s[i] * cur.q[i];
        o = warp_sum(o);
        if (lane == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
        cur = nxt;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) orow[lane + 32 * i] = s[i];
}

template <int N>
constexpr int kConvCols = kGdpK + N * kGdpK + N * kGdpV;   // of a head

// A block row per run.
template <int N>
__global__ void __launch_bounds__(kScanWarps * 32) gdp_scan_kernel(const float* __restrict__ conv, const float* __restrict__ ab,
                                                                   int64_t ld_ab, const float* __restrict__ state,
                                                                   float* __restrict__ state_out, int64_t stride,
                                                                   const RowRun* __restrict__ runs, int heads,
                                                                   float* __restrict__ out) {
    const RowRun u = runs[blockIdx.y];
    if (u.rows <= 0) return;
    const size_t rec = (size_t) u.slot * kRows, st = (size_t) u.slot * stride;
    scan_rows<N>(conv + rec * heads * kConvCols<N>, ab + rec * ld_ab, ld_ab, state + st, state_out + st, u.rows, heads,
                 out + (size_t) u.row * heads * kGdpV);
}

// A block plane per run, a row of it per layer: the state after the kept rows, the window's own when it keeps them all.
template <int N>
__global__ void __launch_bounds__(kScanWarps * 32) gdp_settle_kernel(GdpKept k, const RowRun* __restrict__ runs, int heads) {
    const RowRun u = runs[blockIdx.z];
    if (u.keep <= 0) return;
    const size_t layer = blockIdx.y, sf = (size_t) heads * kGdpV * kGdpK, at = ((size_t) u.slot * k.layers + layer) * sf;
    if (u.keep == u.rows) {
        const int gw = blockIdx.x * kScanWarps + (threadIdx.x >> 5);
        if (gw >= heads * kGdpV) return;
        const size_t o = at + (size_t) gw * kGdpK + (threadIdx.x & 31);
#pragma unroll
        for (int i = 0; i < 4; ++i) k.state[o + 32 * i] = k.state_win[o + 32 * i];
        return;
    }
    const size_t rec = (layer * k.slots + u.slot) * kRows;
    const int64_t ld_ab = (int64_t) heads * (1 + N);
    scan_rows<N>(k.rec + rec * heads * kConvCols<N>, k.ab + rec * ld_ab, ld_ab, k.state + at, k.state + at, u.keep, heads, nullptr);
}

__global__ void gdp_settle_conv_kernel(GdpKept k, const RowRun* __restrict__ runs, int cols, int taps) {
    const RowRun u = runs[blockIdx.z];
    if (u.keep <= 0) return;
    const size_t layer = blockIdx.y;
    conv_commit(k.in + (layer * k.slots + u.slot) * kRows * cols, cols, k.conv + ((size_t) u.slot * k.layers + layer) * (taps - 1) * cols,
                u.keep, cols, taps);
}

// A warp per (row, head): kGdpV values, 2 a lane.
__global__ void gdp_gate_norm_kernel(const float* __restrict__ x, const float* __restrict__ gate, int64_t ld,
                                     const float* __restrict__ w, float eps, int heads, float* __restrict__ y,
                                     Q81* __restrict__ yq, uint16_t* __restrict__ yb) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y, h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    float wn[2] = {0.f, 0.f};   // the norm's weights, read before the wait
    if (h < heads)
#pragma unroll
        for (int i = 0; i < 2; ++i) wn[i] = w[h * kGdpV + lane + 32 * i];
    if (h >= heads) return;
    const float* xr = x + ((size_t) r * heads + h) * kGdpV;
    const float* gr = gate + (size_t) r * ld + (size_t) h * kGdpV;
    float t[2], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float g = gr[lane + 32 * i];
        t[i] = xr[lane + 32 * i] * (g / (1.0f + expf(-g)));
        ss += t[i] * t[i];
    }
    const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) kGdpV + eps);
    const size_t at = ((size_t) r * heads + h) * kGdpV + lane;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float v = t[i] * inv * wn[i];
        if (y) y[at + 32 * i] = v;
        if (yq) q8_1_put(v, yq, (int64_t) at + 32 * i);
        if (yb) put_halves(v, {yb, nullptr}, at + 32 * i);
    }
}

unsigned elems_grid(int64_t n) { return (unsigned) std::min<int64_t>((n + 255) / 256, 65535); }

}  // namespace

void embed_streams(const uint16_t* table, const int32_t* tokens, int rows, int width, float* streams, void* stream) {
    if (rows <= 0) return;
    embed_streams_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(table, tokens, width, kStreams, streams);
    check("embed_streams");
}

void embed_rows(const uint16_t* table, const int32_t* tokens, int rows, int width, float* out, void* stream) {
    if (rows <= 0) return;
    embed_streams_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(table, tokens, width, 1, out);
    check("embed_rows");
}

void latent_combine(const float* e, const float* w, int rows, int k, int width, const float* norm, float eps, float* out,
                    Halves halves, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) throw std::runtime_error("mistral5 latent_combine: more than 16 slots a row");
    if (width > kMaxLatent) throw std::runtime_error("mistral5 latent_combine: more than 1,024 values a row");
    launch(latent_combine_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, w, k, width, norm,
        eps, out, halves);
    check("latent_combine");
}

void add(const float* a, const float* b, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    launch(add_kernel, dim3(elems_grid(n)), dim3(256), 0, (cudaStream_t) stream, a, b, y, n);
    check("add");
}

void replicate_streams(const float* x, int rows, int width, float* streams, void* stream) {
    if (rows <= 0) return;
    launch(replicate_kernel, dim3(rows, kStreams), dim3(256), 0, (cudaStream_t) stream, x, width, streams);
    check("replicate_streams");
}

void copy_rows(const float* src, const int32_t* from, float* dst, const int32_t* to, int n, int width, void* stream) {
    if (n <= 0) return;
    if (width % 4) throw std::runtime_error("mistral5 copy_rows: a multiple of 4 floats");
    launch(copy_rows_kernel, dim3(n), dim3(256), 0, (cudaStream_t) stream, src, from, dst, to, width);
    check("copy_rows");
}

void mtp_concat(const float* e, const float* h, const float* we, const float* wh, float eps, int rows, int width,
                float* out, void* stream, const int32_t* from) {
    if (rows <= 0) return;
    mtp_concat_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(e, h, we, wh, eps, width, out, from);
    check("mtp_concat");
}

void gdp_conv_commit(const float* in, int64_t ld, int64_t in_stride, float* state, int layers, int rows, const GdpShape& s,
                     void* stream) {
    if (rows <= 0 || layers <= 0) return;
    const int cols = s.conv_cols();
    gdp_conv_commit_kernel<<<dim3((unsigned) ((cols + 255) / 256), (unsigned) layers), 256, 0, (cudaStream_t) stream>>>(
        in, ld, in_stride, state, (int64_t) (s.conv - 1) * cols, rows, cols, s.conv);
    check("gdp_conv_commit");
}

void gdp_conv_prep(const float* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s,
                   float* out, float* in_copy, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias,
                   void* stream, const GdpRecords* rec) {
    if (rows <= 0) return;
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv_prep: 2 to 9 taps");
    const int cols = s.conv_cols();
    launch(gdp_conv_prep_kernel, dim3((unsigned) (cols / kGdpK + 1), (unsigned) rows), dim3(kGdpK), 0,
                   (cudaStream_t) stream, proj, ld, w, state, cols, s.conv, out, in_copy, (const float*) ab, rec ? rec->ab : ab,
                   ld_ab, a_log, dt_bias, s.heads, s.n, rec ? rec->at : nullptr, rec ? rec->state : (int64_t) 0);
    check("gdp_conv_prep");
}

void gdp_rates(float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, int rows, const GdpShape& s, void* stream) {
    if (rows <= 0) return;
    launch(gdp_rates_kernel, dim3((unsigned) rows), dim3(kGdpK), 0, (cudaStream_t) stream, ab, ld_ab, a_log, dt_bias, s.heads, s.n);
    check("gdp_rates");
}

namespace {
/// Calls f with the Householder steps as a constant.
template <class F>
void by_steps(int n, F&& f) {
    switch (n) {
    case 1: return f(std::integral_constant<int, 1>{});
    case 2: return f(std::integral_constant<int, 2>{});
    case 3: return f(std::integral_constant<int, 3>{});
    case 4: return f(std::integral_constant<int, 4>{});
    default: throw std::runtime_error("mistral5 gdp_scan: 1 to 4 Householder steps");
    }
}
unsigned scan_blocks(const GdpShape& s) { return (unsigned) ((s.heads * kGdpV + kScanWarps - 1) / kScanWarps); }
}  // namespace

void gdp_scan(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out, int64_t stride,
              const RowRun* runs, int n_runs, const GdpShape& s, float* out, void* stream) {
    if (n_runs <= 0) return;
    by_steps(s.n, [&](auto n) {
        launch(gdp_scan_kernel<n()>, dim3(scan_blocks(s), (unsigned) n_runs), dim3(kScanWarps * 32), 0, (cudaStream_t) stream, conv, ab,
               ld_ab, state, state_out, stride, runs, s.heads, out);
    });
    check("gdp_scan");
}

void gdp_settle(const GdpKept& k, const RowRun* runs, int n_runs, const GdpShape& s, void* stream) {
    if (n_runs <= 0 || k.layers <= 0) return;
    const int cols = s.conv_cols();
    by_steps(s.n, [&](auto n) {
        launch(gdp_settle_kernel<n()>, dim3(scan_blocks(s), (unsigned) k.layers, (unsigned) n_runs), dim3(kScanWarps * 32), 0,
               (cudaStream_t) stream, k, runs, s.heads);
    });
    launch(gdp_settle_conv_kernel, dim3((unsigned) ((cols + 255) / 256), (unsigned) k.layers, (unsigned) n_runs), dim3(256), 0,
           (cudaStream_t) stream, k, runs, cols, s.conv);
    check("gdp_settle");
}

void gdp_gate_norm(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                   float* y, void* yq, void* stream, uint16_t* yb) {
    if (rows <= 0) return;
    launch(gdp_gate_norm_kernel, dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows), dim3(256), 0,
        (cudaStream_t) stream, x, gate, ld, w, eps, s.heads, y, static_cast<Q81*>(yq), yb);
    check("gdp_gate_norm");
}

}  // namespace qwada::models::mistral5
