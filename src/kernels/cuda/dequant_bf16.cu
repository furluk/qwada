// src/kernels/cuda/dequant_bf16.cu - see include/qwada/kernels/dequant_bf16.hpp.
//
// Arithmetic transcribed from ggml/src/ggml-quants.c at the pinned llama.cpp (MIT License, Copyright (c) 2023-2026
// The ggml authors): dequantize_row_q2_0/q4_0/q5_0/q8_0/q3_K/q4_K/q5_K/q6_K/iq4_nl/iq4_xs.
#include "qwada/kernels/dequant_bf16.hpp"
#include "qwada/kernels/iq_kernels.hpp"
#include "qwada/kernels/packed_byte.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include "qwada/log.hpp"

namespace qwada::kernels {
namespace {

__device__ __forceinline__ float h2f(const uint8_t* p) {
    return __half2float(__ushort_as_half((uint16_t) (p[0] | (p[1] << 8))));
}
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    // a NaN (a NaN scale in the block) stays a quiet NaN, as in ggml_compute_fp32_to_bf16 and `bf16_from_f32`:
    // the rounding add below would carry it into -0 or inf
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);          // round to nearest even
    return (uint16_t) (u >> 16);
}
__device__ __forceinline__ void put(uint16_t* o, int i, float v) { o[i] = f2bf(v); }
struct H16 { uint16_t v; };
__device__ __forceinline__ void put(H16* o, int i, float v) { o[i].v = __half_as_ushort(__float2half_rn(v)); }
__device__ __forceinline__ void put(float* o, int i, float v) { o[i] = v; }

template <bool WriteF16>
struct PleInputs {
    uint16_t* bf16;
    uint16_t* f16;
};

template <bool WriteF16>
__device__ __forceinline__ void put(PleInputs<WriteF16> out, int i, float value) {
    // Match the prefill conversion's rounding.
    const uint32_t bits = __float_as_uint(value);
    out.bf16[i] = (uint16_t) ((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    if constexpr (WriteF16) out.f16[i] = __half_as_ushort(__float2half_rn(value));
}

__constant__ int8_t kv_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// One 32-element group `g` (row-major over the whole slice); `out` points at that group's 32 outputs.
template <int TYPE, typename Out>
__device__ __forceinline__ void group32(const uint8_t* row_blocks, int gi_in_row, Out out) {
    if constexpr (TYPE == 30) {                                   // BF16
        const auto* b = reinterpret_cast<const uint16_t*>(row_blocks) + gi_in_row * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) put(out, j, __uint_as_float((uint32_t) b[j] << 16));
    } else if constexpr (TYPE == 42) {                            // Q2_0: 64 per block of 18 B
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 2) * 18;
        const float d = h2f(b);
        const int e0 = (gi_in_row % 2) * 32;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int e = e0 + j;
            const int q = (b[2 + e / 4] >> ((e % 4) * 2)) & 3;
            put(out, j, (float) (q - 1) * d);
        }
    } else if constexpr (TYPE == 2) {                              // Q4_0
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 18;
        const float d = h2f(b);
        for (int j = 0; j < 16; ++j) {
            put(out, j, (float) ((b[2 + j] & 0x0F) - 8) * d);
            put(out, j + 16, (float) ((b[2 + j] >> 4) - 8) * d);
        }
    } else if constexpr (TYPE == 6) {                              // Q5_0
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 22;
        const float d = h2f(b);
        const uint32_t qh = (uint32_t) b[2] | ((uint32_t) b[3] << 8) | ((uint32_t) b[4] << 16) | ((uint32_t) b[5] << 24);
        for (int j = 0; j < 16; ++j) {
            const int xh0 = ((qh >> j) << 4) & 0x10;
            const int xh1 = (qh >> (j + 12)) & 0x10;
            put(out, j, (float) (((b[6 + j] & 0x0F) | xh0) - 16) * d);
            put(out, j + 16, (float) (((b[6 + j] >> 4) | xh1) - 16) * d);
        }
    } else if constexpr (TYPE == 7) {                              // Q5_1
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 24;
        const float d = h2f(b), m = h2f(b + 2);
        const uint32_t qh = (uint32_t) b[4] | ((uint32_t) b[5] << 8) |
                            ((uint32_t) b[6] << 16) | ((uint32_t) b[7] << 24);
        for (int j = 0; j < 16; ++j) {
            const int xh0 = ((qh >> j) & 1) << 4;
            const int xh1 = ((qh >> (j + 16)) & 1) << 4;
            put(out, j, (float) ((b[8 + j] & 15) | xh0) * d + m);
            put(out, j + 16, (float) ((b[8 + j] >> 4) | xh1) * d + m);
        }
    } else if constexpr (TYPE == 8) {                              // Q8_0
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 34;
        const float d = h2f(b);
        for (int j = 0; j < 32; ++j) put(out, j, (float) (int8_t) b[2 + j] * d);
    } else if constexpr (TYPE == 20) {                             // IQ4_NL
        const uint8_t* b = row_blocks + (size_t) gi_in_row * 18;
        const float d = h2f(b);
        for (int j = 0; j < 16; ++j) {
            put(out, j, d * (float) kv_iq4nl[b[2 + j] & 0xf]);
            put(out, j + 16, d * (float) kv_iq4nl[b[2 + j] >> 4]);
        }
    } else if constexpr (TYPE == 11) {                             // Q3_K: hmask[32] qs[64] scales[12] d
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 110;
        const int gi = gi_in_row % 8, n = gi / 4, jj = gi % 4;
        const uint8_t* hm = b;
        const uint8_t* q = b + 32 + n * 32;
        const uint8_t* sc = b + 96;
        const float d_all = h2f(b + 108);
        uint32_t aux[4];
        memcpy(aux, sc, 12);
        const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu, tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int shift = 2 * jj;
        const uint8_t m = (uint8_t) (1u << (n * 4 + jj));
        for (int t = 0; t < 32; ++t) {
            const int is = n * 8 + jj * 2 + (t >= 16 ? 1 : 0);
            const float dl = d_all * (float) (packed_s8(aux[is >> 2], is & 3) - 32);
            put(out, t, dl * (float) ((int) ((q[t] >> shift) & 3) - ((hm[t] & m) ? 0 : 4)));
        }
    } else if constexpr (TYPE == 12) {                             // Q4_K: d dmin scales[12] qs[128]
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 144;
        const int gi = gi_in_row % 8, j64 = gi / 2, hi = gi % 2;
        const float d = h2f(b), dmin = h2f(b + 2);
        int sc, m;
        scale_min_k4(gi, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint8_t* q = b + 16 + 32 * j64;
        for (int l = 0; l < 32; ++l) put(out, l, d1 * (float) (hi ? (q[l] >> 4) : (q[l] & 0xF)) - m1);
    } else if constexpr (TYPE == 13) {                             // Q5_K: d dmin scales[12] qh[32] qs[128]
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 176;
        const int gi = gi_in_row % 8, j64 = gi / 2, hi = gi % 2;
        const float d = h2f(b), dmin = h2f(b + 2);
        int sc, m;
        scale_min_k4(gi, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint8_t* qh = b + 16;
        const uint8_t* ql = b + 48 + 32 * j64;
        const uint8_t u = (uint8_t) (1u << (2 * j64 + hi));
        for (int l = 0; l < 32; ++l) {
            const int nib = hi ? (ql[l] >> 4) : (ql[l] & 0xF);
            put(out, l, d1 * (float) (nib + ((qh[l] & u) ? 16 : 0)) - m1);
        }
    } else if constexpr (TYPE == 14) {                             // Q6_K: ql[128] qh[64] scales[16] d
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 210;
        const int gi = gi_in_row % 8, n = gi / 4, qu = gi % 4;
        const uint8_t* ql = b + 64 * n;
        const uint8_t* qh = b + 128 + 32 * n;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * n;
        const float d = h2f(b + 208);
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            int q;
            if (qu == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
            else if (qu == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
            else if (qu == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
            put(out, l, d * (float) sc[is + 2 * qu] * (float) (q - 32));
        }
    } else if constexpr (TYPE == 23) {                             // IQ4_XS: d scales_h scales_l[4] qs[128]
        const uint8_t* b = row_blocks + (size_t) (gi_in_row / 8) * 136;
        const int ib = gi_in_row % 8;
        const float d = h2f(b);
        const uint16_t scales_h = (uint16_t) (b[2] | (b[3] << 8));
        const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        const uint8_t* qs = b + 8 + 16 * ib;
        for (int j = 0; j < 16; ++j) {
            put(out, j, dl * (float) kv_iq4nl[qs[j] & 0xf]);
            put(out, j + 16, dl * (float) kv_iq4nl[qs[j] >> 4]);
        }
    }
}

__device__ __forceinline__ void store_ple_group(uint16_t* dst, const uint16_t* src) {
    auto* out = reinterpret_cast<uint4*>(dst);
    const auto* in = reinterpret_cast<const uint4*>(src);
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = in[i];
}

template <int Type, int Bytes, bool WriteF16>
__device__ __forceinline__ void unpack_ple_group(const uint8_t* block, uint16_t* bf16, uint16_t* f16, int64_t group) {
    const size_t at = (size_t) group * 32;
    alignas(16) uint16_t bf16_group[32];
    alignas(16) uint16_t f16_group[32];
    group32<Type>(block + group * Bytes, 0, PleInputs<WriteF16>{bf16_group, f16_group});
    store_ple_group(bf16 + at, bf16_group);
    if constexpr (WriteF16) store_ple_group(f16 + at, f16_group);
}

template <int Type, int Bytes, bool WriteF16>
__global__ void unpack_ple_inputs_kernel(const uint8_t* __restrict__ blocks, int64_t groups,
                                         uint16_t* __restrict__ bf16, uint16_t* __restrict__ f16) {
    const int64_t group = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (group < groups) unpack_ple_group<Type, Bytes, WriteF16>(blocks, bf16, f16, group);
}

// One thread per 32-value group.  VEC: the group's outputs are collected in registers and written as 16-byte stores
// (the destination is 16-byte aligned and a group is 32 values), instead of 32 scalar stores.
template <int TYPE, typename T, bool VEC>
__global__ void dequant_kernel(const uint8_t* __restrict__ blocks, int64_t row_bytes, int64_t row0, int64_t rows,
                               int64_t groups_per_row, T* __restrict__ out) {
    const int64_t g = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= rows * groups_per_row) return;
    const int64_t r = g / groups_per_row, gi = g % groups_per_row;
    const uint8_t* row = blocks + (row0 + r) * row_bytes;
    if constexpr (VEC) {
        T tmp[32];
        group32<TYPE>(row, (int) gi, tmp);
        constexpr int n16 = 32 * (int) sizeof(T) / 16;
        const uint4* src = reinterpret_cast<const uint4*>(tmp);
        uint4* dst = reinterpret_cast<uint4*>(out + g * 32);
#pragma unroll
        for (int i = 0; i < n16; ++i) dst[i] = src[i];
    } else {
        group32<TYPE>(row, (int) gi, out + g * 32);
    }
}

// A lane decodes one aligned store. Four neighbours share a scale and a warp spans a Q5_K block.
template <int Type>
__global__ void dense_f16_kernel(const uint8_t* __restrict__ blocks, int64_t count, uint4* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int offset = (threadIdx.x & 3) * 8;
    alignas(16) H16 v[8];
    if constexpr (Type == 13) {
        const uint8_t* b = blocks + (i / 32) * 176;
        const int g = (threadIdx.x & 31) / 4;
        int sc, m;
        scale_min_k4(g, b + 4, sc, m);
        const float d = h2f(b) * sc, bias = h2f(b + 2) * m;
        const uint2 hi = *reinterpret_cast<const uint2*>(b + 16 + offset);
        const uint2 lo = *reinterpret_cast<const uint2*>(b + 48 + 32 * (g / 2) + offset);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q = ((packed_byte(lo, j) >> ((g & 1) * 4)) & 15) | (((packed_byte(hi, j) >> g) & 1) << 4);
            put(v, j, d * (float) q - bias);
        }
    } else {
        static_assert(Type == 8);
        const uint8_t* b = blocks + (i / 4) * 34;
        const float d = h2f(b);
#pragma unroll
        for (int j = 0; j < 8; ++j) put(v, j, (float) (int8_t) b[2 + offset + j] * d);
    }
    out[i] = *reinterpret_cast<const uint4*>(v);
}

bool geometry(int type, int& block_elems, int& block_bytes) {
    switch (type) {
    case 2: block_elems = 32; block_bytes = 18; return true;
    case 6: block_elems = 32; block_bytes = 22; return true;
    case 7: block_elems = 32; block_bytes = 24; return true;
    case 8: block_elems = 32; block_bytes = 34; return true;
    case 20: block_elems = 32; block_bytes = 18; return true;
    case 11: block_elems = 256; block_bytes = 110; return true;
    case 12: block_elems = 256; block_bytes = 144; return true;
    case 13: block_elems = 256; block_bytes = 176; return true;
    case 14: block_elems = 256; block_bytes = 210; return true;
    case 23: block_elems = 256; block_bytes = 136; return true;
    case 42: block_elems = 64; block_bytes = 18; return true;
    default: return false;
    }
}

template <typename T>
void launch(int type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, T* out, void* stream) {
    int be = 0, bb = 0;
    if (!geometry(type, be, bb) || cols % be != 0 || rows <= 0) {
        qwada::log::error("qwada", "dequant: unsupported type %d or shape %lld x %lld", type, (long long) rows,
                     (long long) cols);
        std::exit(1);
    }
    const int64_t row_bytes = cols / be * bb, gpr = cols / 32, total = rows * gpr;
    const unsigned grid = (unsigned) ((total + 255) / 256);
    const uint8_t* p = (const uint8_t*) blocks;
    cudaStream_t st = (cudaStream_t) stream;
    const bool vec = (reinterpret_cast<uintptr_t>(out) & 15) == 0;
#define DEQUANT_CASE(TY) \
    if (vec) dequant_kernel<TY, T, true><<<grid, 256, 0, st>>>(p, row_bytes, row0, rows, gpr, out); \
    else dequant_kernel<TY, T, false><<<grid, 256, 0, st>>>(p, row_bytes, row0, rows, gpr, out); \
    break
    switch (type) {
    case 2: DEQUANT_CASE(2);
    case 6: DEQUANT_CASE(6);
    case 7: DEQUANT_CASE(7);
    case 8:
    case 13:
        if constexpr (std::is_same_v<T, H16>) {
            if (vec && (type == 8 || (reinterpret_cast<uintptr_t>(p) & 7) == 0)) {
                const auto* src = p + row0 * row_bytes;
                auto* dst = reinterpret_cast<uint4*>(out);
                const int64_t count = total * 4;
                const unsigned blocks8 = (unsigned) ((count + 255) / 256);
                if (type == 8) dense_f16_kernel<8><<<blocks8, 256, 0, st>>>(src, count, dst);
                else dense_f16_kernel<13><<<blocks8, 256, 0, st>>>(src, count, dst);
                break;
            }
        }
        if (type == 8) { DEQUANT_CASE(8); }
        DEQUANT_CASE(13);
    case 11: DEQUANT_CASE(11);
    case 12: DEQUANT_CASE(12);
    case 14: DEQUANT_CASE(14);
    case 20: DEQUANT_CASE(20);
    case 23: DEQUANT_CASE(23);
    case 42: DEQUANT_CASE(42);
    }
#undef DEQUANT_CASE
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { qwada::log::error("qwada", "dequant launch: %s", cudaGetErrorString(e)); std::exit(1); }
}

// A thread four codes: value = +-1.mmm 2^(e - 7) 2^(scale - 127), whose three mantissa bits BF16 holds.
__global__ void mxfp8_bf16_kernel(const uint8_t* __restrict__ blocks, int64_t words, uint16_t* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const int c = (int) (i & 31);
    const uint8_t* b = blocks + (i >> 5) * 132;
    const uint32_t head = *reinterpret_cast<const uint32_t*>(b), code = *reinterpret_cast<const uint32_t*>(b + 4 + 4 * c);
    const uint32_t e = (head >> (c & ~7)) & 0xffu;
    const float d = e == 0xffu ? 0.0f : e == 0u ? __uint_as_float(0x00400000u) : __uint_as_float(e << 23);
    uint16_t v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t q = (code >> (8 * k)) & 0xffu, m = q & 0x7fu;
        const float a = m < 8u ? (float) m * 0x1p-9f : __uint_as_float((m << 20) + (120u << 23));
        v[k] = f2bf(q & 0x80u ? -a * d : a * d);
    }
    reinterpret_cast<uint2*>(out)[i] = make_uint2(v[0] | (uint32_t) v[1] << 16, v[2] | (uint32_t) v[3] << 16);
}

}  // namespace

bool dequant_bf16_supported(int ggml_type) noexcept {
    int a, b;
    return geometry(ggml_type, a, b);
}

namespace {
// the i-quant formats (llama.cpp's dequantizers, iq_kernels.cu)
bool iq_only(int t) { return t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 29; }
}  // namespace

void dequant_bf16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                  void* stream) {
    launch<uint16_t>(ggml_type, blocks, row0, rows, cols, out, stream);
}

void dequant_f16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                 void* stream) {
    if (iq_only(ggml_type)) {
        iq_dequant_f16(ggml_type, (const uint8_t*) blocks + (size_t) row0 * iq_row_bytes(ggml_type, cols), rows * cols,
                       out, stream);
        return;
    }
    launch<H16>(ggml_type, blocks, row0, rows, cols, reinterpret_cast<H16*>(out), stream);
}

void dequant_f32(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, float* out, void* stream) {
    if (iq_only(ggml_type)) {
        iq_dequant_f32(ggml_type, (const uint8_t*) blocks + (size_t) row0 * iq_row_bytes(ggml_type, cols), rows * cols,
                       out, stream);
        return;
    }
    launch<float>(ggml_type, blocks, row0, rows, cols, out, stream);
}

void unpack_ple_inputs(int type, const void* blocks, int64_t count, uint16_t* bf16, uint16_t* f16, void* stream) {
    constexpr int threads = 128;
    const int64_t groups = count / 32;
    const unsigned grid = (unsigned) ((groups + threads - 1) / threads);
    const auto launch = [&]<int Type, int Bytes>() {
        const auto* packed = static_cast<const uint8_t*>(blocks);
        const auto st = (cudaStream_t) stream;
        if (f16 != nullptr) unpack_ple_inputs_kernel<Type, Bytes, true><<<grid, threads, 0, st>>>(packed, groups, bf16, f16);
        else unpack_ple_inputs_kernel<Type, Bytes, false><<<grid, threads, 0, st>>>(packed, groups, bf16, f16);
    };
    switch (type) {
        case 6: launch.operator()<6, 22>(); break;
        case 8: launch.operator()<8, 34>(); break;
        case 20: launch.operator()<20, 18>(); break;
        case 30: launch.operator()<30, 64>(); break;
        default:
            qwada::log::error("qwada", "PLE input unpack: unsupported type %d", type);
            std::exit(1);
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        qwada::log::error("qwada", "PLE input unpack: %s", cudaGetErrorString(status));
        std::exit(1);
    }
}

void mxfp8_bf16(const void* blocks, int64_t rows, int64_t cols, uint16_t* out, void* stream) {
    const int64_t words = rows * cols / 4;
    if (words <= 0) return;
    mxfp8_bf16_kernel<<<(unsigned) ((words + 255) / 256), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(blocks), words, out);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        qwada::log::error("qwada", "MXFP8 to BF16: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace qwada::kernels
