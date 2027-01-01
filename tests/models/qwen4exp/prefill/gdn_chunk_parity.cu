// tests/models/qwen4exp/prefill/gdn_chunk_parity.cu - the prompt path's chunked DeltaNet recurrence (gdn_recurrence,
// src/models/qwen4exp/prefill/gdn_chunked.cu) against the token-serial FP32 kernel it replaced and a double-precision CPU reference.
//
// Synthetic inputs of the model's shape (16 key heads, 48 value heads - GDN_TEST_HV, 32 in the build for
// Qwen4-35B-A3B - head size 128, q/k not yet normalized), a
// non-zero state as after an earlier chunk.  Checked: the output before the norm and the state after the chunk, for
// every value head against the old kernel and for three heads against the CPU reference; and the split check (the
// same tokens in two calls, the second starting off the 16-token grid, against one call).
// Gates come in two mixes: the regular one (decay per token in e^-0.82..e^-0.02) and an extreme one (a tenth of the value
// heads at g in [-30, -5], a tenth at g = -1e-6), at T up to 32768 (a whole production chunk in one call); every output
// and state must be finite.
//   gdn_chunk_parity [--exclusive-cuda] [seed]          the checks
//   gdn_chunk_parity [--exclusive-cuda] --bench         and the timings at T = 4096, 16384 and 32768 (one layer), old and new alternating
#include "../../../exclusive_cuda.hpp"
#include "../../../../src/models/qwen4exp/prefill/gdn_projection.hpp"
#ifdef QWADA_GDN_CUTLASS
#include "../../../../src/models/qwen4exp/prefill/gdn_cutlass.hpp"
#endif
#include "qwada/models/qwen4exp/prefill/kernels.hpp"
#include "qwada/models/qwen4exp/shape.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <random>
#include <vector>

namespace {

#ifndef GDN_TEST_HV
#define GDN_TEST_HV 48
#endif
constexpr int S = 128, HK = 16, HV = GDN_TEST_HV, C = 2 * HK * S + HV * S;
constexpr bool flash = HV == qwada::models::qwen4exp::kFlash.gdn_v;
constexpr int projection_width = flash ? qwada::models::qwen4exp::kFlash.embd : qwada::models::qwen4exp::kA3b.embd;
static_assert(HV == qwada::models::qwen4exp::kFlash.gdn_v || HV == qwada::models::qwen4exp::kA3b.gdn_v, "a built shape's value heads");
constexpr float EPS = 1e-6f;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ------------------------------------------------------------------ the kernel before (verbatim)
__device__ __forceinline__ void gdn_cp4(float* smem, const float* gmem) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
}
__device__ __forceinline__ void gdn_cp16(float* smem, const float* gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
}
__device__ __forceinline__ void gdn_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void gdn_cp_wait_prev() { asm volatile("cp.async.wait_group 1;\n" ::); }
constexpr int VPK = HV / HK;
constexpr int GDN_WC = 16, GDN_WNCB = S / GDN_WC, GDN_WTB = 16;
__global__ void __launch_bounds__(GDN_WC * 8) gdn_rec_wl_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                const float* __restrict__ gate,
                                                                const float* __restrict__ beta,
                                                                float* __restrict__ oc_out, int64_t T) {
    constexpr int TB = GDN_WTB, NT = GDN_WC * 8, QKP = S / 4, VP = GDN_WC / 4;   // threads, 16-byte pieces
    __shared__ __align__(16) float sq[2][TB][S];
    __shared__ __align__(16) float sk[2][TB][S];
    __shared__ __align__(16) float sv[2][TB][VPK][GDN_WC];
    __shared__ float sg[2][TB][VPK], sb[2][TB][VPK];
    const int qh = blockIdx.x / GDN_WNCB, cb = blockIdx.x % GDN_WNCB;
    const int tid = threadIdx.x, lane = tid & 31, rg = lane & 7, c = 4 * (tid >> 5) + (lane >> 3);
    const int col = cb * GDN_WC + c;
    float s[VPK][16];   // [value head][4 m + e]: row 4 rg + 32 m + e
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int j = 0; j < VPK; ++j)
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                s[j][4 * m + e] = state[(size_t) (4 * rg + 32 * m + e) * rs + (size_t) (qh + j * HK) * S + col];
    const int64_t nblk = (T + TB - 1) / TB;
    auto stage = [&](int64_t k) {   // tokens [k * TB, k * TB + TB) into buffer k & 1
        const int bb = (int) (k & 1);
        const int64_t t0 = k * TB;
        for (int p = tid; p < TB * 2 * QKP; p += NT) {
            const int i = p / (2 * QKP), w = p % (2 * QKP), isk = w / QKP, jj = (w % QKP) * 4;
            if (t0 + i < T)
                gdn_cp16(isk ? &sk[bb][i][jj] : &sq[bb][i][jj], h + (t0 + i) * C + (isk ? HK * S : 0) + qh * S + jj);
        }
        for (int p = tid; p < TB * VPK * VP; p += NT) {
            const int i = p / (VPK * VP), w = p % (VPK * VP), j = w / VP, jj = (w % VP) * 4;
            if (t0 + i < T)
                gdn_cp16(&sv[bb][i][j][jj], h + (t0 + i) * C + 2 * HK * S + (qh + j * HK) * S + cb * GDN_WC + jj);
        }
        for (int p = tid; p < 2 * TB * VPK; p += NT) {
            const int isb = p / (TB * VPK), w = p % (TB * VPK), i = w / VPK, j = w % VPK;
            if (t0 + i < T)
                gdn_cp4(isb ? &sb[bb][i][j] : &sg[bb][i][j], (isb ? beta : gate) + (t0 + i) * HV + qh + j * HK);
        }
    };
    if (nblk > 0) stage(0);
    gdn_cp_commit();
    for (int64_t k = 0; k < nblk; ++k) {
        __syncthreads();   // every warp is done with block k - 1, the buffer stage(k + 1) fills
        if (k + 1 < nblk) stage(k + 1);
        gdn_cp_commit();
        gdn_cp_wait_prev();
        __syncthreads();
        const int bb = (int) (k & 1);
        const int n = (int) ((T - k * TB) < TB ? (T - k * TB) : TB);
#pragma unroll 2
        for (int i = 0; i < n; ++i) {
            const int64_t t = k * TB + i;
            const float4* k4 = reinterpret_cast<const float4*>(&sk[bb][i][4 * rg]);
            const float4* q4 = reinterpret_cast<const float4*>(&sq[bb][i][4 * rg]);
            float kc[16], qc[16];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float4 a = k4[8 * m], b = q4[8 * m];
                kc[4 * m] = a.x; kc[4 * m + 1] = a.y; kc[4 * m + 2] = a.z; kc[4 * m + 3] = a.w;
                qc[4 * m] = b.x; qc[4 * m + 1] = b.y; qc[4 * m + 2] = b.z; qc[4 * m + 3] = b.w;
            }
            float g[VPK], kv[VPK], delta[VPK], o[VPK];
#pragma unroll
            for (int j = 0; j < VPK; ++j) { g[j] = __expf(sg[bb][i][j]); kv[j] = 0.0f; o[j] = 0.0f; }
#pragma unroll
            for (int r = 0; r < 16; ++r)
#pragma unroll
                for (int j = 0; j < VPK; ++j) kv[j] = fmaf(s[j][r], kc[r], kv[j]);
#pragma unroll
            for (int x = 1; x < 8; x <<= 1)
#pragma unroll
                for (int j = 0; j < VPK; ++j) kv[j] += __shfl_xor_sync(0xffffffffu, kv[j], x);
#pragma unroll
            for (int j = 0; j < VPK; ++j) delta[j] = (sv[bb][i][j][c] - g[j] * kv[j]) * sb[bb][i][j];
#pragma unroll
            for (int r = 0; r < 16; ++r)
#pragma unroll
                for (int j = 0; j < VPK; ++j) {
                    s[j][r] = fmaf(g[j], s[j][r], kc[r] * delta[j]);
                    o[j] = fmaf(s[j][r], qc[r], o[j]);
                }
#pragma unroll
            for (int x = 1; x < 8; x <<= 1)
#pragma unroll
                for (int j = 0; j < VPK; ++j) o[j] += __shfl_xor_sync(0xffffffffu, o[j], x);
            if (rg < VPK)   // row group j writes value head j's output
                oc_out[t * HV * S + (qh + rg * HK) * S + col] =
                    (rg == 0 ? o[0] : rg == 1 ? o[1] : o[2]) * rsqrtf((float) S);
        }
    }
#pragma unroll
    for (int j = 0; j < VPK; ++j)
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                state[(size_t) (4 * rg + 32 * m + e) * rs + (size_t) (qh + j * HK) * S + col] = s[j][4 * m + e];
}
__global__ void gdn_l2_kernel(float* __restrict__ h, float eps) {
    const int64_t t = blockIdx.y;
    const int head = blockIdx.x;
    float* x = h + t * C + head * S;
    const float v = x[threadIdx.x];
    float sq = warp_sum(v * v);
    __shared__ float part[4];
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    __syncthreads();
    const float ss = part[0] + part[1] + part[2] + part[3];
    x[threadIdx.x] = v * rsqrtf(ss + eps);
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__global__ void __launch_bounds__(S) gdn_out_norm_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                         float eps, const float* __restrict__ y,
                                                         uint16_t* __restrict__ y16) {
    __shared__ float wsum[4];
    const int64_t t = blockIdx.x;
    const int head = blockIdx.y, col = threadIdx.x;
    const size_t at = (size_t) t * HV * S + (size_t) head * S + col;
    const float oc = y[at];
    float sp = warp_sum(oc * oc);
    if ((col & 31) == 0) wsum[col >> 5] = sp;
    __syncthreads();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float v = oc * rsqrtf(ss / (float) S + eps) * gamma[col] * sigm(z[t * HV * S + head * S + col]);
    y16[at] = __half_as_ushort(__float2half_rn(v));
}

// ------------------------------------------------------------------ synthetic inputs
__device__ __forceinline__ uint32_t mix(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return (uint32_t) x;
}
__device__ __forceinline__ float uni(uint64_t key) { return ((mix(key) >> 8) + 0.5f) * (1.0f / 16777216.0f); }
__device__ __forceinline__ float gauss(uint64_t key) {
    const float u1 = uni(key * 2 + 1), u2 = uni(key * 2 + 2);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}
__global__ void fill_gauss(float* x, int64_t n, float scale, uint64_t seed, float offset = 0.0f) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        x[i] = offset + scale * gauss(seed * 0x9E3779B97F4A7C15ULL + (uint64_t) i);
}
// gate = log of the decay, beta in (0, 1).  Mode 0: mostly near 1, some strong.  Mode 1 (extreme): value heads
// 0, 10, 20, ... decay hard (g in [-30, -5]: the decay of a few tokens underflows a prefix product) and heads 1, 11, 21, ...
// barely at all (g = -1e-6), the rest as mode 0.
__global__ void fill_gates(float* gate, float* beta, int64_t n, uint64_t seed, int mode) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float u = uni(seed * 0x9E3779B97F4A7C15ULL + 7 * (uint64_t) i);
        const int head = (int) (i % HV);
        gate[i] = -0.02f - 0.8f * u * u * u;
        if (mode == 1 && head % 10 == 0) gate[i] = -5.0f - 25.0f * u;
        if (mode == 1 && head % 10 == 1) gate[i] = -1e-6f;
        beta[i] = 1.0f / (1.0f + expf(-gauss(seed * 0xD1B54A32D192ED03ULL + (uint64_t) i)));
    }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, n * sizeof(T) + 256), "cudaMalloc");
    return p;
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}

struct Inputs {
    int64_t T = 0;
    float *h = nullptr, *hn = nullptr, *gate = nullptr, *beta = nullptr, *z = nullptr, *gamma = nullptr, *state0 = nullptr;
    Inputs(int64_t t, uint64_t seed, int mode = 0) : T(t) {
        h = dalloc<float>((size_t) T * C);
        hn = dalloc<float>((size_t) T * C);
        gate = dalloc<float>((size_t) T * HV);
        beta = dalloc<float>((size_t) T * HV);
        z = dalloc<float>((size_t) T * HV * S);
        gamma = dalloc<float>(S);
        state0 = dalloc<float>((size_t) S * HV * S);
        fill_gauss<<<4096, 256>>>(h, T * C, 1.0f, seed);
        ck(cudaMemcpy(hn, h, (size_t) T * C * 4, cudaMemcpyDeviceToDevice), "copy");
        gdn_l2_kernel<<<dim3(2 * HK, (unsigned) T), S>>>(hn, EPS);   // what the old kernel read
        fill_gates<<<1024, 256>>>(gate, beta, T * HV, seed + 1, mode);
        fill_gauss<<<4096, 256>>>(z, T * HV * S, 1.0f, seed + 2);
        fill_gauss<<<1, 128>>>(gamma, S, 0.1f, seed + 3, 1.0f);
        fill_gauss<<<1024, 256>>>(state0, (int64_t) S * HV * S, 0.05f, seed + 4);
        ck(cudaDeviceSynchronize(), "inputs");
    }
    ~Inputs() { cudaFree(h); cudaFree(hn); cudaFree(gate); cudaFree(beta); cudaFree(z); cudaFree(gamma); cudaFree(state0); }
};

struct Bufs {
    float *state, *y;
    uint16_t* y16;
    void* work;
    explicit Bufs(int64_t T) {
        state = dalloc<float>((size_t) S * HV * S);
        y = dalloc<float>((size_t) T * HV * S);
        y16 = dalloc<uint16_t>((size_t) T * HV * S);
        ck(cudaMalloc(&work, qwada::prefill::gdn_work_bytes(T) + 256), "work");
    }
    ~Bufs() { cudaFree(state); cudaFree(y); cudaFree(y16); cudaFree(work); }
};
void run_old(const Inputs& in, Bufs& b, int64_t T) {
    ck(cudaMemcpy(b.state, in.state0, (size_t) S * HV * S * 4, cudaMemcpyDeviceToDevice), "state");
    gdn_rec_wl_kernel<<<HK * GDN_WNCB, GDN_WC * 8>>>(b.state, in.hn, in.gate, in.beta, b.y, T);
    gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S>>>(in.z, in.gamma, EPS, b.y, b.y16);
}
void run_new(const Inputs& in, Bufs& b, int64_t T) {
    ck(cudaMemcpy(b.state, in.state0, (size_t) S * HV * S * 4, cudaMemcpyDeviceToDevice), "state");
    qwada::prefill::gdn_recurrence(b.state, in.h, in.gate, in.beta, in.z, in.gamma, EPS, b.work, b.y, b.y16, T, nullptr);
}

struct Err {
    double rms, worst;   // relative RMS, worst absolute over the largest reference magnitude
};
Err compare(const float* x, const double* r, size_t n, size_t stride = 1, size_t count = 0) {
    double d2 = 0, r2 = 0, dm = 0, rm = 0;
    if (count == 0) count = n;
    for (size_t i = 0; i < count; ++i) {
        const size_t at = i * stride;
        if (!std::isfinite(x[at])) return {NAN, NAN};
        const double d = (double) x[at] - r[i];
        d2 += d * d; r2 += r[i] * r[i];
        dm = std::max(dm, std::fabs(d)); rm = std::max(rm, std::fabs(r[i]));
    }
    return {r2 > 0 ? std::sqrt(d2 / r2) : std::sqrt(d2), rm > 0 ? dm / rm : dm};
}
Err compare_f(const std::vector<float>& x, const std::vector<float>& r) {
    std::vector<double> rd(r.begin(), r.end());
    return compare(x.data(), rd.data(), r.size());
}

// the recurrence for one value head in double: q/k normalized, S = g S + k (beta (v - g S^T k))^T, o = S^T q / sqrt(S)
void cpu_head(const std::vector<float>& h, const std::vector<float>& gate, const std::vector<float>& beta,
              const std::vector<float>& st0, int head, int64_t T, std::vector<double>& out, std::vector<double>& st) {
    const int qh = head % HK;
    st.assign((size_t) S * S, 0.0);
    for (int r = 0; r < S; ++r)
        for (int c = 0; c < S; ++c) st[(size_t) r * S + c] = st0[(size_t) r * HV * S + (size_t) head * S + c];
    out.assign((size_t) T * S, 0.0);
    std::vector<double> q(S), k(S), kv(S);
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h.data() + (size_t) t * C;
        double qs = 0, ks = 0;
        for (int i = 0; i < S; ++i) { q[i] = ht[qh * S + i]; k[i] = ht[HK * S + qh * S + i]; qs += q[i] * q[i]; ks += k[i] * k[i]; }
        const double qi = 1.0 / std::sqrt(qs + EPS), ki = 1.0 / std::sqrt(ks + EPS);
        for (int i = 0; i < S; ++i) { q[i] *= qi; k[i] *= ki; }
        const double g = std::exp((double) gate[(size_t) t * HV + head]), b = beta[(size_t) t * HV + head];
        for (int c = 0; c < S; ++c) {
            double a = 0;
            for (int r = 0; r < S; ++r) a += st[(size_t) r * S + c] * k[r];
            kv[c] = a;
        }
        for (int c = 0; c < S; ++c) {
            const double d = (ht[2 * HK * S + head * S + c] - g * kv[c]) * b;
            double o = 0;
            for (int r = 0; r < S; ++r) {
                double& s = st[(size_t) r * S + c];
                s = g * s + k[r] * d;
                o += s * q[r];
            }
            out[(size_t) t * S + c] = o / std::sqrt((double) S);
        }
    }
}

// bars: the chunked form rounds q/k and the state update's Delta to BF16 (see docs/precision/index.md)
constexpr double kRms = 1e-2, kWorst = 1.5e-2;

double g_worst_seen = 0;   // the largest worst-element error any gated comparison reported

int check(int64_t T, uint64_t seed, int mode = 0) {
    Inputs in(T, seed, mode);
    const size_t st_n = (size_t) S * HV * S, y_n = (size_t) T * HV * S;
    Bufs o(T), n(T);
    run_old(in, o, T);
    run_new(in, n, T);
    ck(cudaDeviceSynchronize(), "run");
    const auto yo = down(o.y, y_n), yn = down(n.y, y_n), so = down(o.state, st_n), sn = down(n.state, st_n);
    const Err ey = compare_f(yn, yo), es = compare_f(sn, so);
    int fails = 0;
    auto verdict = [&](const Err& e) {
        const bool ok = std::isfinite(e.rms) && e.rms < kRms && e.worst < kWorst;
        if (std::isfinite(e.worst)) g_worst_seen = std::max(g_worst_seen, e.worst);
        fails += !ok;
        return ok ? "" : " FAIL";
    };
    std::printf("T=%-6lld %s gates: new vs old kernel: output rel RMS %.2e worst %.2e%s, state rel RMS %.2e worst %.2e%s\n",
                (long long) T, mode ? "extreme" : "regular", ey.rms, ey.worst, verdict(ey), es.rms, es.worst, verdict(es));
    // CPU reference for three heads (one per value-head group)
    const auto h = down(in.h, (size_t) T * C), gate = down(in.gate, (size_t) T * HV), beta = down(in.beta, (size_t) T * HV),
               st0 = down(in.state0, st_n);
    const std::vector<int> heads = mode ? std::vector<int>{0, 1, 17, HV - 1} : std::vector<int>{0, 17, HV - 1};
    for (int head : heads) {
        std::vector<double> ro, rs;
        cpu_head(h, gate, beta, st0, head, T, ro, rs);
        // gather this head's output and state
        std::vector<float> ynh((size_t) T * S), yoh((size_t) T * S), snh((size_t) S * S), soh((size_t) S * S);
        for (int64_t t = 0; t < T; ++t)
            for (int c = 0; c < S; ++c) {
                ynh[(size_t) t * S + c] = yn[((size_t) t * HV + head) * S + c];
                yoh[(size_t) t * S + c] = yo[((size_t) t * HV + head) * S + c];
            }
        for (int r = 0; r < S; ++r)
            for (int c = 0; c < S; ++c) {
                snh[(size_t) r * S + c] = sn[(size_t) r * HV * S + (size_t) head * S + c];
                soh[(size_t) r * S + c] = so[(size_t) r * HV * S + (size_t) head * S + c];
            }
        const Err a = compare(ynh.data(), ro.data(), ro.size()), b = compare(snh.data(), rs.data(), rs.size());
        const Err c = compare(yoh.data(), ro.data(), ro.size()), d = compare(soh.data(), rs.data(), rs.size());
        std::printf("         head %2d vs CPU double: new output %.2e/%.2e%s state %.2e/%.2e%s | old output %.2e/%.2e "
                    "state %.2e/%.2e\n", head, a.rms, a.worst, verdict(a), b.rms, b.worst, verdict(b), c.rms, c.worst,
                    d.rms, d.worst);
    }
    // split: the same tokens in two calls, the second off the 16-token grid
    if (T > 40) {
        const int64_t T1 = 37 + (T / 3 / 16) * 16;
        ck(cudaMemcpy(n.state, in.state0, st_n * 4, cudaMemcpyDeviceToDevice), "state");
        qwada::prefill::gdn_recurrence(n.state, in.h, in.gate, in.beta, in.z, in.gamma, EPS, n.work, n.y, n.y16, T1, nullptr);
        qwada::prefill::gdn_recurrence(n.state, in.h + T1 * C, in.gate + T1 * HV, in.beta + T1 * HV, in.z + T1 * HV * S,
                                        in.gamma, EPS, n.work, n.y + T1 * HV * S, n.y16 + T1 * HV * S, T - T1, nullptr);
        ck(cudaDeviceSynchronize(), "split");
        const auto ys = down(n.y, y_n), ss = down(n.state, st_n);
        const Err e1 = compare_f(ys, yn), e2 = compare_f(ss, sn);
        std::printf("         split at %lld vs one call: output rel RMS %.2e worst %.2e%s, state rel RMS %.2e worst %.2e%s\n",
                    (long long) T1, e1.rms, e1.worst, verdict(e1), e2.rms, e2.worst, verdict(e2));
    }
    return fails;
}

// Check the raw recurrence, final state and half-precision projection input across a tile boundary.
int check_tiles() {
    constexpr int T = 257, split = 128;
    constexpr size_t count = T * HV * S, states = S * HV * S;
    Inputs in(T, 764);
    Bufs b(T);
    auto read = [&] {
        std::vector<uint8_t> bytes;
        bytes.reserve(states * sizeof(float) + count * (sizeof(float) + sizeof(uint16_t)));
        auto append = [&](auto* data, size_t size) {
            const auto v = down(reinterpret_cast<const uint8_t*>(data), size);
            bytes.insert(bytes.end(), v.begin(), v.end());
        };
        append(b.state, states * sizeof(float));
        append(b.y, count * sizeof(float));
        append(b.y16, count * sizeof(uint16_t));
        return bytes;
    };
    run_new(in, b, T);
    const auto full = read();
    uint64_t hash = 14695981039346656037ull;
    for (uint8_t byte : full) hash = (hash ^ byte) * 1099511628211ull;
    ck(cudaMemset(b.y, 0xff, count * sizeof(float)), "clear y");
    ck(cudaMemset(b.y16, 0xff, count * sizeof(uint16_t)), "clear y16");
    run_new(in, b, split);
    qwada::prefill::gdn_recurrence(b.state, in.h + split * C, in.gate + split * HV, in.beta + split * HV,
                                    in.z + split * HV * S, in.gamma, EPS, b.work, b.y + split * HV * S,
                                    b.y16 + split * HV * S, T - split, nullptr);
    const bool ok = read() == full;
    std::printf("Recurrence hash %016llx, aligned split %s\n", (unsigned long long) hash, ok ? "matches" : "FAIL");
    return !ok;
}

float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0f : v[v.size() / 2];
}

#ifdef QWADA_GDN_CUTLASS
constexpr int projection_rows = 8191;
constexpr int two_sum_rows = flash ? 8577 : 8193;
constexpr int gate_two_sum_rows = 8193;

// Alternate the full products and the scan's regular batch and largest tail.
template<class Run>
bool time_projection(const char* name, int width, Run run, int full_rows = projection_rows) {
    const int heights[] = {full_rows, full_rows, 1024, 2047};
    constexpr int cases = std::size(heights);
    std::vector<float> times[cases];
    cudaEvent_t start, end;
    ck(cudaEventCreate(&start), "projection start");
    ck(cudaEventCreate(&end), "projection end");
    bool ok = true;
    for (int i = 0; i < 13; ++i) for (int j = 0; j < cases; ++j) {
        const int index = (i & 1) ? cases - 1 - j : j;
        ck(cudaEventRecord(start), "projection start");
        ok &= run(index != 0, heights[index]);
        ck(cudaEventRecord(end), "projection end");
        ck(cudaEventSynchronize(end), "projection sync");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, start, end), "projection time");
        if (i >= 3) times[index].push_back(ms);
    }
    for (int i = 0; i < cases; ++i) {
        const double work = 2.0 * heights[i] * width * projection_width / 1e9;
        const float ms = median(times[i]);
        std::printf("GDN %s %s T=%d %.2f us %.2f TFLOP/s\n", name, i ? "fused" : "cuBLAS",
                    heights[i], 1000 * ms, work / ms);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(end);
    return ok;
}

// Compare the full convolution and its history, including partial final tiles. Keep the reference
// product width fixed so that the short tails cannot select a different cuBLAS reduction.
bool check_cutlass_conv(qwada::prefill::Gemm& gm, const uint16_t* input, float* history, const float* w,
                        float* qkv, float* h, bool timing, bool two_sums) {
    namespace P = qwada::prefill;
    constexpr int N = projection_width;
    const int rows = two_sums ? two_sum_rows : (flash ? projection_rows : 1536);
    const auto x = down(input, rows * N);
    const auto weights = down(gm.scratch(), C * N);
    const auto conv = down(w, C * 4);
    auto fp = [](uint16_t bits) { return double(__half2float(__ushort_as_half(bits))); };
    double worst_abs = 0, worst_rel = 0;
    bool ok = true;
    for (int t : {1024, 1025, 1026, 1279, rows}) {
        fill_gauss<<<256, 128>>>(history, 3 * C, 0.5f, 22);
        const auto initial = down(history, 3 * C);
        gm.f16(input, gm.scratch(), qkv, rows, C, N);
        P::gdn_conv(history, qkv, w, h, t, nullptr);
        const auto ref = down(h, t * C);
        const auto hist = down(history, 3 * C);
        ck(cudaMemset(h, 0xff, t * C * sizeof(float)), "clear convolution");
        fill_gauss<<<256, 128>>>(history, 3 * C, 0.5f, 22);
        if (!P::detail::gdn_cutlass_conv(input, gm.scratch(), history, w, qkv, h, t, two_sums, nullptr)) return false;
        const auto got = down(h, t * C);
        const auto tail = down(history, 3 * C);
        ok &= std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0;
        ok &= std::memcmp(hist.data(), tail.data(), hist.size() * sizeof(float)) == 0;
        for (int r : {0, 1, 2, 3, 31, 32, 127, 128, 129, 130, t - 3, t - 2, t - 1}) {
            for (int c : {0, 1, 31, 63, 64, C / 2, C - 1}) {
                double sum = 0;
                for (int k = 0; k < 4; ++k) {
                    const int p = r - 3 + k;
                    double value = 0;
                    if (p < 0) value = initial[3 * c + p + 3];
                    else for (int j = 0; j < N; ++j) value += fp(x[p * N + j]) * fp(weights[c * N + j]);
                    sum += conv[4 * c + k] * value;
                }
                const double cpu = sum / (1 + std::exp(-sum));
                const double error = std::abs(got[r * C + c] - cpu);
                worst_abs = std::max(worst_abs, error);
                worst_rel = std::max(worst_rel, error / std::max(1e-12, std::abs(cpu)));
                ok &= error <= 1e-5 * (1 + std::abs(cpu));
            }
        }
    }
    std::printf("CUTLASS convolution and history T=%d %s, vs CPU max abs %.3g rel %.3g\n",
                rows, ok ? "match" : "FAIL", worst_abs, worst_rel);
    if (timing) ok &= time_projection(two_sums ? "QKV alternating" : "QKV", C, [&](bool fused, int n) {
        if (fused) return P::detail::gdn_cutlass_conv(input, gm.scratch(), history, w, qkv, h, n, two_sums, nullptr);
        gm.f16(input, gm.scratch(), qkv, n, C, N);
        P::gdn_conv(history, qkv, w, h, n, nullptr);
        return true;
    }, two_sums ? two_sum_rows : projection_rows);
    return ok;
}

bool check_gate(qwada::prefill::Gemm& gm, const uint16_t* input, float* y, float* z, const float* gamma,
                uint16_t* out, bool timing, bool two_sums) {
    constexpr int K = projection_width, width = HV * S;
    const int rows = two_sums ? gate_two_sum_rows : projection_rows;
    fill_gauss<<<256, 128>>>(y, rows * width, 0.5f, 372);
    auto run = [&](bool fused, int n, int offset = 0) {
        if (fused) return qwada::prefill::detail::gdn_cutlass_gate(input + offset * K, gm.scratch(), y + offset * width,
                                                                  gamma, EPS, out, n, two_sums, nullptr);
        gm.f16(input, gm.scratch(), z, rows, width, K);
        gdn_out_norm_kernel<<<dim3(n, HV), S>>>(z, gamma, EPS, y, out);
        return true;
    };
    run(false, rows);
    const auto ref = down(out, rows * width);
    uint64_t hash = 14695981039346656037ull;
    for (uint16_t v : ref) hash = (hash ^ v) * 1099511628211ull;
    std::printf("GDN gate reference T=%d hash %016llx\n", rows, (unsigned long long) hash);
    bool ok = true;
    for (int n : {1, 63, 64, 65, 1024, 2047, rows}) {
        const int offset = n == rows ? 0 : 7;
        const int count = (n + (n < rows)) * width;
        ck(cudaMemset(out, 0xff, count * sizeof(uint16_t)), "clear gate");
        ok &= run(true, n, offset);
        const auto got = down(out, count);
        ok &= std::equal(got.begin(), got.begin() + n * width, ref.begin() + offset * width);
        ok &= std::all_of(got.begin() + n * width, got.end(), [](uint16_t v) { return v == 0xffff; });
    }
    const auto g = down(gamma, S);
    auto fp = [](uint16_t v) { return double(__half2float(__ushort_as_half(v))); };
    double worst_abs = 0, worst_rel = 0;
    for (int row : {0, 64, rows - 1}) {
        const auto x = down(input + row * K, K);
        for (int h : {0, HV / 2, HV - 1}) {
            const auto w = down(gm.scratch() + h * S * K, S * K);
            const int at = row * width + h * S;
            const auto v = down(y + at, S);
            const auto actual = down(out + at, S);
            double ss = 0;
            for (float a : v) ss += double(a) * a;
            for (int j = 0; j < S; ++j) {
                double dot = 0;
                for (int i = 0; i < K; ++i) dot += fp(x[i]) * fp(w[j * K + i]);
                const double cpu = v[j] / std::sqrt(ss / S + EPS) * g[j] / (1 + std::exp(-dot));
                const double err = std::abs(fp(actual[j]) - cpu);
                worst_abs = std::max(worst_abs, err);
                worst_rel = std::max(worst_rel, err / std::max(1e-8, std::abs(cpu)));
                ok &= err < 0.001 * (1 + std::abs(cpu));
            }
        }
    }
    std::printf("CUTLASS gate %s, vs CPU max abs %.4g rel %.4g\n", ok ? "match" : "FAIL", worst_abs, worst_rel);
    if (timing) ok &= time_projection(two_sums ? "gate alternating" : "gate", width, run, rows);
    return ok;
}
#endif

// Exercise the production scratch aliases and compare all values that survive the scan.
int check_scan(int64_t T, bool timing, bool project = false, bool fused = false) {
    namespace P = qwada::prefill;
    constexpr int N = projection_width;
    P::Gemm gm;
    uint16_t* input = nullptr;
    if (project) {
        std::string err;
        bool supported = P::detail::gdn_tile_rows(T);
#ifdef QWADA_GDN_CUTLASS
        if (fused) supported = P::detail::gdn_cutlass_rows(T);
#endif
        if (!supported || !gm.init(nullptr, C * N, err)) return 1;
        std::mt19937 rng(4119);
        auto fill = [&](uint16_t* dst, size_t count) {
            std::vector<uint16_t> data(count);
            for (auto& v : data) v = (uint16_t) ((rng() & 0x83ff) | ((7 + rng() % 6) << 10));
            ck(cudaMemcpy(dst, data.data(), count * sizeof(uint16_t), cudaMemcpyHostToDevice), "projection input");
        };
        input = dalloc<uint16_t>(T * N);
        fill(input, T * N);
        fill(gm.scratch(), C * N);
    }
    Inputs in(T, 111, 1);
    Bufs b(T);
    float* w = dalloc<float>(4 * C);
    float* history = dalloc<float>(3 * C);
    float* qkv = dalloc<float>(std::max<size_t>(T * C, P::gdn_work_bytes(T) / sizeof(float)));
    fill_gauss<<<256, 128>>>(w, 4 * C, 0.25f, 33);
    cudaEvent_t start, end;
    ck(cudaEventCreate(&start), "start");
    ck(cudaEventCreate(&end), "end");
    std::vector<float> times[2];
    std::vector<uint16_t> reference;
    std::vector<uint8_t> state, hist;
    bool ok = true;
    bool project_gate = false;
#ifdef QWADA_GDN_CUTLASS
    if (fused && (T == projection_rows || T == two_sum_rows))
        ok &= check_cutlass_conv(gm, input, history, w, qkv, in.hn, timing, T == two_sum_rows);
    if (fused && (T == projection_rows || T == gate_two_sum_rows))
        ok &= check_gate(gm, input, b.y, in.z, in.gamma, b.y16, timing, T == gate_two_sum_rows);
    project_gate = fused && P::detail::gdn_gate_rows(T);
#endif
    for (int rep = 0; rep < (timing ? 13 : 1); ++rep) {
        for (int j = 0; j < 2; ++j) {
            const int tiled = j ^ (rep & 1);
            ck(cudaMemcpy(b.state, in.state0, S * HV * S * sizeof(float), cudaMemcpyDeviceToDevice), "state");
            fill_gauss<<<256, 128>>>(history, 3 * C, 0.5f, 22);
            if (!project) ck(cudaMemcpy(qkv, in.h, T * C * sizeof(float), cudaMemcpyDeviceToDevice), "qkv");
            auto* out = reinterpret_cast<uint16_t*>(in.hn);
            ck(cudaEventRecord(start), "scan start");
            if (project_gate && !tiled) gm.f16(input, gm.scratch(), in.z, T, HV * S, N);
#ifdef QWADA_GDN_CUTLASS
            if (fused && tiled) {
                ok &= P::detail::gdn_cutlass_scan(input, gm.scratch(), b.state, history, qkv, w, in.gate, in.beta,
                                                  project_gate ? nullptr : in.z, project_gate ? gm.scratch() : nullptr,
                                                  in.gamma, EPS, in.hn, b.y, T, nullptr);
            } else
#endif
            if (project && P::detail::gdn_tile_rows(T) && (tiled || fused)) {
                P::detail::gdn_project_scan(gm, input, gm.scratch(), b.state, history, qkv, w, in.gate, in.beta,
                                             in.z, in.gamma, EPS, in.hn, b.y, T);
            } else if (project) {
                gm.f16(input, gm.scratch(), qkv, T, C, N);
                P::gdn_scan(b.state, history, qkv, w, in.gate, in.beta, in.z, in.gamma, EPS, in.hn, b.y, T, nullptr);
            } else if (tiled) {
                P::gdn_scan(b.state, history, qkv, w, in.gate, in.beta, in.z, in.gamma, EPS, in.hn, b.y, T, nullptr);
            } else {
                P::gdn_conv(history, qkv, w, in.hn, T, nullptr);
                P::gdn_recurrence(b.state, in.hn, in.gate, in.beta, in.z, in.gamma, EPS, qkv, b.y, out, T, nullptr);
            }
            ck(cudaEventRecord(end), "scan end");
            ck(cudaEventSynchronize(end), "scan sync");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, start, end), "scan time");
            if (rep >= 3) times[tiled].push_back(ms);
            if (rep == 0) {
                const auto y = down(out, T * HV * S);
                const auto s = down(reinterpret_cast<uint8_t*>(b.state), S * HV * S * sizeof(float));
                const auto h = down(reinterpret_cast<uint8_t*>(history), 3 * C * sizeof(float));
                if (tiled) ok &= reference == y && state == s && hist == h;
                else {
                    reference = y;
                    state = s;
                    hist = h;
                    ck(cudaMemset(in.hn, 0xff, T * C * sizeof(float)), "clear");
                }
            }
        }
    }
    std::printf("GDN %sscan T=%lld: output, state and history %s", fused ? "CUTLASS " : project ? "QKV + " : "", (long long) T,
                ok ? "match" : "FAIL");
    if (timing) std::printf(fused ? ", cuBLAS %.3f ms, fused %.3f ms" : ", full %.3f ms, tiled %.3f ms",
                            median(times[0]), median(times[1]));
    std::printf("\n");
    cudaEventDestroy(start);
    cudaEventDestroy(end);
    cudaFree(qkv);
    cudaFree(history);
    cudaFree(w);
    if (input) cudaFree(input);
    return !ok;
}

#ifdef QWADA_GDN_CUTLASS
// At a mark the scan's state and history are those of its rows before it alone, and the mark changes nothing after it.
int check_mark(int64_t T, int64_t row) {
    namespace P = qwada::prefill;
    constexpr int N = projection_width;
    P::Gemm gm;
    std::string err;
    if (!gm.init(nullptr, C * N, err)) return 1;
    std::mt19937 rng(977);
    auto fill = [&](uint16_t* dst, size_t count) {
        std::vector<uint16_t> data(count);
        for (auto& v : data) v = (uint16_t) ((rng() & 0x83ff) | ((7 + rng() % 6) << 10));
        ck(cudaMemcpy(dst, data.data(), count * sizeof(uint16_t), cudaMemcpyHostToDevice), "mark input");
    };
    uint16_t* input = dalloc<uint16_t>(T * N);
    fill(input, T * N);
    fill(gm.scratch(), C * N);
    Inputs in(T, 111, 1);
    Bufs b(T);
    const size_t ns = S * HV * S, nh = 3 * C;
    float *w = dalloc<float>(4 * C), *history = dalloc<float>(nh), *at_state = dalloc<float>(ns), *at_history = dalloc<float>(nh);
    float* qkv = dalloc<float>(std::max<size_t>(T * C, P::gdn_work_bytes(T) / sizeof(float)));
    fill_gauss<<<256, 128>>>(w, 4 * C, 0.25f, 33);
    const bool gate = P::detail::gdn_gate_rows(T);
    const auto reset = [&] {
        ck(cudaMemcpy(b.state, in.state0, ns * sizeof(float), cudaMemcpyDeviceToDevice), "state");
        fill_gauss<<<256, 128>>>(history, nh, 0.5f, 22);
    };
    bool ok = true, reached = false;
    std::vector<float> state[2], hist[2];
    std::vector<uint16_t> y[2];
    for (int marked = 0; marked < 2; ++marked) {
        reset();
        P::detail::GdnMark mark;
        if (marked) mark = {row, [&] {
            reached = true;
            ck(cudaMemcpyAsync(at_state, b.state, ns * sizeof(float), cudaMemcpyDeviceToDevice, nullptr), "mark state");
            ck(cudaMemcpyAsync(at_history, history, nh * sizeof(float), cudaMemcpyDeviceToDevice, nullptr), "mark history");
        }};
        ok &= P::detail::gdn_cutlass_scan(input, gm.scratch(), b.state, history, qkv, w, in.gate, in.beta, gate ? nullptr : in.z,
                                          gate ? gm.scratch() : nullptr, in.gamma, EPS, in.hn, b.y, T, nullptr, mark);
        y[marked] = down(reinterpret_cast<uint16_t*>(in.hn), T * HV * S);
        state[marked] = down(b.state, ns);
        hist[marked] = down(history, nh);
    }
    ok &= reached && y[0] == y[1] && state[0] == state[1] && hist[0] == hist[1];
    reset();   // the whole read's projection, the recurrence over the rows before the mark alone
    gm.f16(input, gm.scratch(), qkv, T, C, N);
    P::gdn_scan(b.state, history, qkv, w, in.gate, in.beta, in.z, in.gamma, EPS, in.hn, b.y, row, nullptr);
    ok &= down(b.state, ns) == down(at_state, ns) && down(history, nh) == down(at_history, nh);
    std::printf("GDN CUTLASS scan T=%lld, mark at %lld: %s\n", (long long) T, (long long) row, ok ? "match" : "FAIL");
    for (void* p : {(void*) input, (void*) w, (void*) history, (void*) at_state, (void*) at_history, (void*) qkv}) cudaFree(p);
    return !ok;
}
#endif

void bench(int64_t T) {
    Inputs in(T, 0xB3);
    Bufs b(T);
    run_new(in, b, T);
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    const int warm = 3, rounds = 10;
    std::vector<float> tm[2];
    for (int i = 0; i < warm + rounds; ++i)
        for (int j = 0; j < 2; ++j) {
            const int v = (i + j) % 2;
            if (v == 0) ck(cudaMemcpy(in.hn, in.h, (size_t) T * C * 4, cudaMemcpyDeviceToDevice), "copy");
            cudaEventRecord(e0);
            if (v == 0) {   // the old path: the norm pass, the recurrence, the output norm
                gdn_l2_kernel<<<dim3(2 * HK, (unsigned) T), S>>>(in.hn, EPS);
                gdn_rec_wl_kernel<<<HK * GDN_WNCB, GDN_WC * 8>>>(b.state, in.hn, in.gate, in.beta, b.y, T);
                gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S>>>(in.z, in.gamma, EPS, b.y, b.y16);
            } else {
                qwada::prefill::gdn_recurrence(b.state, in.h, in.gate, in.beta, in.z, in.gamma, EPS, b.work, b.y, b.y16, T,
                                                nullptr);
            }
            cudaEventRecord(e1);
            ck(cudaEventSynchronize(e1), "timed");
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            if (i >= warm) tm[v].push_back(ms);
        }
    const float r0 = median(tm[0]), r1 = median(tm[1]);
    // the chunked form's tensor-core work per layer: HV heads x T x (K S, Q S, K^T Delta: 3 x 2 x 128 x 128)
    const double tf = (double) HV * (double) T * 3 * 2 * 128 * 128 * 1e-12;
    std::printf("  T = %6lld one layer: old (l2 + recurrence + norm) %7.2f ms, new (prepare + chunks + norm) %7.2f ms  "
                "%.2fx (%.1f TFLOP/s on the state products)\n",
                (long long) T, r0, r1, r0 / r1, tf / (r1 * 1e-3));
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false, exclusive = false;
    uint64_t seed = 0x5EED;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--bench")) do_bench = true;
        else if (!std::strcmp(argv[i], "--exclusive-cuda")) {
            exclusive = true;
        } else seed = std::strtoull(argv[i], nullptr, 0);
    }
    if (exclusive && !qwada::test::claim_cuda()) return 1;
    cudaDeviceProp p{};
    ck(cudaGetDeviceProperties(&p, 0), "props");
    namespace Q = qwada::models::qwen4exp;
    Q::active_shape_index_ref() = HV == Q::kA3b.gdn_v ? Q::kA3bShape : Q::kFlashShape;
    std::printf("gdn_chunk_parity on %s (sm_%d%d), %d value heads, seed %llu\n", p.name, p.major, p.minor, HV,
                (unsigned long long) seed);
    int fails = 0;
    fails += check_tiles();
    if (HV == Q::kA3b.gdn_v) {
#ifdef QWADA_GDN_CUTLASS
        for (int T : {4097, 4224, 4225, 4353, 4417, 5406, 5407, 8193, 8194, 11392, 11393, 11787, 11788, 12353, 14976, 14977})
            fails += check_scan(T, do_bench, true, true);
#endif
        for (int T : {4094, 4097, 4544, 4609, 16385}) fails += qwada::prefill::detail::gdn_tile_rows(T);
        for (int T : {4095, 4545, 4607, 4608, 8191, 8192, 10443, 16384}) {
            fails += check_scan(T, do_bench, true);
#ifdef QWADA_GDN_CUTLASS
            fails += check_scan(T, do_bench, true, true);
#endif
        }
    } else {
        fails += qwada::prefill::detail::gdn_tile_rows(8192);
#ifdef QWADA_GDN_CUTLASS
        for (int T : {4095, 4225, 4289, 4481, 4608, 4865, 8193, 8194, 8577, 8578, 8960, 10689, 11859, 11904, 11905})
            fails += check_scan(T, do_bench, true, true);
        for (int T : {4959, 4960, 17040, 17041, 17043}) fails += check_scan(T, do_bench, true, true);
        for (int T : {8191, 8192, 10113, 10239, 10240, 12161, 12287, 13519, 16383, 16384})
            fails += check_scan(T, do_bench, true, true);
#endif
    }
#ifdef QWADA_GDN_CUTLASS
    for (int T : {4094, 32769})
        fails += qwada::prefill::detail::gdn_gate_rows(T);
    for (int T : {8191, 8192, 16383, 16384, 24575, 24576, 31999, 32000, 32767, 32768})
        fails += !qwada::prefill::detail::gdn_gate_rows(T);
    // FNV-1a over the measured cuBLAS reduction choices in ascending row order.
    uint64_t hash = 14695981039346656037ull, gate_hash = hash;
    for (int T = 4095; T <= 32768; ++T) {
        fails += !qwada::prefill::detail::gdn_cutlass_rows(T);
        hash = (hash ^ uint64_t(qwada::prefill::detail::gdn_two_sums(T))) * 1099511628211ull;
        const int sums = qwada::prefill::detail::gdn_gate_rows(T)
            ? 1 + int(qwada::prefill::detail::gdn_gate_two_sums(T)) : 0;
        gate_hash = (gate_hash ^ uint64_t(sums)) * 1099511628211ull;
    }
    if (gate_hash != (flash ? 0x159e5d710b0b64afull : 0x2304bc9fade37985ull)) {
        std::printf("FAIL gate reduction choices %016llx\n", (unsigned long long) gate_hash);
        ++fails;
    }
    if (hash != (flash ? 0xa7932e45c126a063ull : 0x45a05ca64a47b436ull)) {
        std::printf("FAIL QKV reduction choices %016llx\n", (unsigned long long) hash);
        ++fails;
    }
    for (int T : {4094, 32769}) fails += qwada::prefill::detail::gdn_cutlass_rows(T);
    for (const auto& [T, row] : {std::pair{4097, 1024}, {4097, 3072}, {9000, 7168}, {16384, 15360}, {27648, 26624}, {32768, 30720}})
        fails += check_mark(T, row);
    for (int T : {8363, 16385, 16949, 32766})
        fails += check_scan(T, do_bench, true, true);
    for (int T : {16639, 16640, 24575, 24576, 29696, 31744, 32000, 32767, 32768})
        fails += check_scan(T, do_bench, true, true);
#endif
    for (int64_t T : {1, 1279, 1280, 2048, 2055, 4099}) fails += check_scan(T, false);
    if (do_bench) {
        for (int64_t T : {2048, 6144, 16384}) fails += check_scan(T, true);
        for (int64_t T : {4096, 16384, 32768}) bench(T);
    } else {
        for (int64_t T : {1, 5, 16, 17, 100, 1000, 4099}) fails += check(T, seed + (uint64_t) T);
        // the decay's extremes, and a whole production chunk in one call
        for (int64_t T : {100, 1000, 4099}) fails += check(T, seed + (uint64_t) T, 1);
        fails += check(32768, seed + 32768);
        fails += check(32768, seed + 32769, 1);
        int ndev = 0;
        if (!exclusive) ck(cudaGetDeviceCount(&ndev), "devices");
        for (int d = 1; d < ndev; ++d) {
            ck(cudaSetDevice(d), "set device");
            std::printf("device %d\n", d);
            fails += check(1000, seed + 1000);
        }
        std::printf("gdn_chunk_parity: %d failures (worst element seen %.2e, bar %.1e)\n", fails, g_worst_seen, kWorst);
    }
    return fails ? 1 : 0;
}
