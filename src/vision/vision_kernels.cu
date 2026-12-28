// src/vision/vision_kernels.cu - see vision_kernels.cuh.
#include "vision_kernels.cuh"

#include <cstdint>

namespace qwada::vision {

namespace {

constexpr int E = 1152, H = 16, D = 72, DS = 88;   // DS: shared-memory row stride (halves), conflict-free
constexpr int kWarps = 8, BQ = kWarps * 16, BK = 64;

// bilinear source taps along one axis of the 48-entry table, align-corners
__device__ __forceinline__ void axis_taps(int out_n, int i, int& i0, int& i1, float& d) {
    constexpr int S = 48;
    float sf = (float) out_n / S;
    if (out_n > 1) sf = (float) (out_n - 1) / (S - 1);
    const float v = (float) i / sf;
    int a = (int) floorf(v), b = a + 1;
    a = max(0, min(a, S - 1));
    b = max(0, min(b, S - 1));
    d = fmaxf(0.0f, fminf(v - (float) a, 1.0f));
    i0 = a;
    i1 = b;
}

// merge-order row -> patch row and column
__device__ __forceinline__ void patch_pos(int t, int gx, int& py, int& px) {
    const int g = t >> 2, r = t & 3, per = gx >> 1;
    py = (g / per) * 2 + (r >> 1);
    px = (g % per) * 2 + (r & 1);
}

// one block a patch: channel, row, column; the processor's fused rescale and normalise
__global__ void patches_k(const uint8_t* rgb, float* out, int gx) {
    int py, px;
    patch_pos(blockIdx.x, gx, py, px);
    const int i = threadIdx.x, c = i / 256, y = py * 16 + i % 256 / 16, x = px * 16 + i % 16;
    out[(size_t) blockIdx.x * 768 + i] = ((float) rgb[((size_t) y * gx * 16 + x) * 3 + c] - 127.5f) / 127.5f;
}

__global__ void embed_finish_k(float* x, const float* bias, const float* pos, int gx, int gy) {
    const int t = blockIdx.x, S = 48;
    int py, px, x0, x1, y0, y1;
    float dx, dy;
    patch_pos(t, gx, py, px);
    axis_taps(gx, px, x0, x1, dx);
    axis_taps(gy, py, y0, y1, dy);
    for (int c = threadIdx.x; c < E; c += blockDim.x) {
        const float a = pos[((size_t) y0 * S + x0) * E + c], b = pos[((size_t) y0 * S + x1) * E + c],
                    cc = pos[((size_t) y1 * S + x0) * E + c], d = pos[((size_t) y1 * S + x1) * E + c];
        const float pe = a * (1 - dx) * (1 - dy) + b * dx * (1 - dy) + cc * (1 - dx) * dy + d * dx * dy;
        x[(size_t) t * E + c] += bias[c] + pe;
    }
}

__global__ void rope_table_k(float* tab, int n, int gx) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int py, px;
    patch_pos(t, gx, py, px);
    const float ts = powf(10000.0f, -2.0f / 36);
    float th = (float) py;
    for (int j = 0; j < 36; ++j) {
        if (j == 18) th = (float) px;
        float s, c;
        sincosf(th, &s, &c);
        tab[((size_t) t * 36 + j) * 2] = c;
        tab[((size_t) t * 36 + j) * 2 + 1] = s;
        th *= ts;
    }
}

// one warp a row: 36 values a lane
__global__ void layernorm_k(const float* x, const float* w, const float* b, __nv_bfloat16* y, int n, float eps) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= n) return;
    const float* xr = x + (size_t) row * E;
    float v[36];
    float s = 0;
#pragma unroll
    for (int i = 0; i < 36; ++i) { v[i] = xr[i * 32 + lane]; s += v[i]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s / E;
    float q = 0;
#pragma unroll
    for (int i = 0; i < 36; ++i) { const float d = v[i] - mean; q += d * d; }
#pragma unroll
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    const float inv = 1.0f / sqrtf(q / E + eps);
#pragma unroll
    for (int i = 0; i < 36; ++i) {
        const int c = i * 32 + lane;
        y[(size_t) row * E + c] = __float2bfloat16_rn((v[i] - mean) * inv * w[c] + b[c]);
    }
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma1688(float* c, const uint32_t* a, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
}

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float exp2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Flash attention, one head and 128 queries a block (16 query rows a warp).  The 72 columns of QK^T go in four k-steps of 16
// and one of 8; P.V has 9 n-tiles.  The queries reach the registers through the keys' buffer.  A step's loads are all issued
// before its first store, so a block waits for memory once a step.  The grid's rows are the pictures of each head in turn.
__global__ void __launch_bounds__(kWarps * 32) attention_k(const __half* __restrict__ Q, const __half* __restrict__ K,
                                                    const __half* __restrict__ V, __nv_bfloat16* __restrict__ O, int n,
                                                    int pictures, float scale_log2) {
    constexpr int T = kWarps * 32, kLoads = (BK * 9 + T - 1) / T;
    __shared__ __align__(16) __half sK[(BQ > BK ? BQ : BK) * DS], sV[BK * DS];
    const int h = blockIdx.y, q0 = blockIdx.x * BQ, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gq = lane >> 2, tg = lane & 3;
    const __half* Qh = Q + (size_t) h * n * D;
    const __half* Kh = K + (size_t) h * n * D;
    const __half* Vh = V + (size_t) h * n * D;
    const auto word = [&](int r, int c) { return *reinterpret_cast<const uint32_t*>(&sK[r * DS + c]); };
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (int i = tid; i < BQ * 9; i += T) {
        const int r = i / 9, c = i % 9 * 8;
        *reinterpret_cast<uint4*>(&sK[r * DS + c]) = q0 + r < n ? *reinterpret_cast<const uint4*>(Qh + (size_t) (q0 + r) * D + c) : zero4;
    }
    __syncthreads();
    uint32_t qa[4][4], qb[2];
    const int r0 = warp * 16 + gq;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        qa[kk][0] = word(r0, kk * 16 + tg * 2);
        qa[kk][1] = word(r0 + 8, kk * 16 + tg * 2);
        qa[kk][2] = word(r0, kk * 16 + tg * 2 + 8);
        qa[kk][3] = word(r0 + 8, kk * 16 + tg * 2 + 8);
    }
    qb[0] = word(r0, 64 + tg * 2);
    qb[1] = word(r0 + 8, 64 + tg * 2);
    float o[9][4];
#pragma unroll
    for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    for (int k0 = 0; k0 < n; k0 += BK) {
        __syncthreads();
        uint4 keys[kLoads], values[kLoads];
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            const int i = j * T + tid, r = i / 9, c = i % 9 * 8;
            keys[j] = values[j] = zero4;
            if (i < BK * 9 && k0 + r < n) {
                keys[j] = *reinterpret_cast<const uint4*>(Kh + (size_t) (k0 + r) * D + c);
                values[j] = *reinterpret_cast<const uint4*>(Vh + (size_t) (k0 + r) * D + c);
            }
        }
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            const int i = j * T + tid, at = i / 9 * DS + i % 9 * 8;
            if (i < BK * 9) {
                *reinterpret_cast<uint4*>(&sK[at]) = keys[j];
                *reinterpret_cast<uint4*>(&sV[at]) = values[j];
            }
        }
        __syncthreads();
        float s[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
                mma16816(s[nt], qa[kk], word(nt * 8 + gq, kk * 16 + tg * 2), word(nt * 8 + gq, kk * 16 + tg * 2 + 8));
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) mma1688(s[nt], qb, word(nt * 8 + gq, 64 + tg * 2));
        if (k0 + BK > n)
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    if (k0 + nt * 8 + tg * 2 + (e & 1) >= n) s[nt][e] = -INFINITY;
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                s[nt][e] *= scale_log2;
                if (e < 2) mx0 = fmaxf(mx0, s[nt][e]); else mx1 = fmaxf(mx1, s[nt][e]);
            }
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o2));
        }
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = exp2_ftz(m0 - mn0), al1 = exp2_ftz(m1 - mn1);
        m0 = mn0;
        m1 = mn1;
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = exp2_ftz(s[nt][0] - mn0);
            s[nt][1] = exp2_ftz(s[nt][1] - mn0);
            s[nt][2] = exp2_ftz(s[nt][2] - mn1);
            s[nt][3] = exp2_ftz(s[nt][3] - mn1);
            sum0 += s[nt][0] + s[nt][1];
            sum1 += s[nt][2] + s[nt][3];
        }
        l0 = l0 * al0 + sum0;
        l1 = l1 * al1 + sum1;
#pragma unroll
        for (int dt = 0; dt < 9; ++dt) {
            o[dt][0] *= al0; o[dt][1] *= al0;
            o[dt][2] *= al1; o[dt][3] *= al1;
        }
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[4];
            a[0] = pack_half2(s[2 * kt][0], s[2 * kt][1]);
            a[1] = pack_half2(s[2 * kt][2], s[2 * kt][3]);
            a[2] = pack_half2(s[2 * kt + 1][0], s[2 * kt + 1][1]);
            a[3] = pack_half2(s[2 * kt + 1][2], s[2 * kt + 1][3]);

#pragma unroll
            for (int dt = 0; dt < 9; ++dt) {
                uint32_t b0, b1;
                const uint32_t addr = (uint32_t) __cvta_generic_to_shared(&sV[(kt * 16 + (lane & 15)) * DS + dt * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(addr));
                mma16816(o[dt], a, b0, b1);
            }
        }
    }
#pragma unroll
    for (int o2 = 1; o2 <= 2; o2 <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o2);
    }
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    const int ra = q0 + warp * 16 + gq, rb = ra + 8;
    const int first = h % pictures * n;
#pragma unroll
    for (int dt = 0; dt < 9; ++dt) {
        const int col = h / pictures * D + dt * 8 + tg * 2;
        if (ra < n) *reinterpret_cast<__nv_bfloat162*>(&O[(size_t) (first + ra) * E + col]) = __floats2bfloat162_rn(o[dt][0] * i0, o[dt][1] * i0);
        if (rb < n) *reinterpret_cast<__nv_bfloat162*>(&O[(size_t) (first + rb) * E + col]) = __floats2bfloat162_rn(o[dt][2] * i1, o[dt][3] * i1);
    }
}

inline unsigned blocks(size_t total, int per) { return (unsigned) ((total + per - 1) / per); }

}  // namespace

void launch_patches(const uint8_t* rgb, float* out, int n, int gx, cudaStream_t s) { patches_k<<<n, 768, 0, s>>>(rgb, out, gx); }
void launch_embed_finish(float* x, const float* bias, const float* pos_table, int n, int gx, int gy, cudaStream_t s) {
    embed_finish_k<<<n, 128, 0, s>>>(x, bias, pos_table, gx, gy);
}
void launch_rope_table(float* tab, int n, int gx, cudaStream_t s) { rope_table_k<<<blocks(n, 128), 128, 0, s>>>(tab, n, gx); }
void launch_layernorm(const float* x, const float* w, const float* b, __nv_bfloat16* y, int n, float eps, cudaStream_t s) {
    layernorm_k<<<blocks(n, 4), 128, 0, s>>>(x, w, b, y, n, eps);
}
void launch_attention(const __half* q, const __half* k, const __half* v, __nv_bfloat16* out, int n, int pictures,
                      float scale_log2, cudaStream_t s) {
    attention_k<<<dim3(blocks(n, BQ), H * pictures), kWarps * 32, 0, s>>>(q, k, v, out, n, pictures, scale_log2);
}
}  // namespace qwada::vision
