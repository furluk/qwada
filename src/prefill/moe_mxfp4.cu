// src/prefill/moe_mxfp4.cu - see include/qwada/prefill/moe_mxfp4.hpp.
//
// The arithmetic. A weight is w = d_w u' with u' = 2 w / 2^e an integer in -12..12. The kernels multiply u = u' + 12 (0..24):
//     sum u' a = sum u a - 12 sum a,
// the activations' own sum is stored with their block. An MMA starts at the bits of 1.5 2^23, so its int32 result read as a
// float is 1.5 2^23 + sum u a exactly, and the block stores c = -(1.5 2^23 + 12 sum a).
//
// The K order. Byte j of a weight block holds value j (low nibble) and j + 16. A code is a prmt selector nibble: its low three
// bits pick the magnitude's byte, its sign bit turns the byte to zero, so four codes of one 16-bit half become four values in
// one prmt from the table of the positive codes and one from that of the negative ones. An MMA register thus holds values
// {4 t, 4 t + 16, 4 t + 1, 4 t + 17} (first half of k) or {4 t + 2, 4 t + 18, 4 t + 3, 4 t + 19}; the activations are stored
// in that order (act_pos), a lane's two registers side by side.
#include "qwada/prefill/moe_mxfp4.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace qwada::prefill::mxfp4 {
namespace {

constexpr int kEmbd = 768, kFF = 4096;
constexpr int kStep = 128;                  // values of K a stage: 4 blocks
constexpr int kBlk = 17, kWRow = 4 * kBlk;  // bytes of a weight block, of a row's stage
constexpr int kARow = kStep + 4 * 8;        // bytes of an activation row's stage: 128 codes, {d, c} a block
constexpr int kTile = 128, kWRows = 256;    // tokens and weight rows of a work item
constexpr int kThreads = 512;               // 16 warps: 4 along the weight rows (64 each) x 4 along the tokens (32 each)
constexpr int kStages = 2;
// The down rows by columns (qwada/kernels/cpu/mxfp4_cols.hpp): a lane group finds its warp's eight rows in a word a column.
constexpr int kUnit = 128;
constexpr size_t kUnitScales = (size_t) kFF / 32 * kUnit, kUnitBytes = kUnitScales + (size_t) kFF * (kUnit / 2);
// The up rows in units of 32 (qwada/kernels/cpu/mxfp4_avx2.hpp).
constexpr int kUpUnit = 32;
constexpr size_t kUpUnitScales = (size_t) kEmbd / 32 * kUpUnit, kUpUnitBytes = 17 * kUpUnitScales;
constexpr int kStage = kWRows * kWRow + kTile * kARow;
constexpr int kSmem = kStages * kStage + 2 * kTile * 4;
constexpr uint32_t kMagic = 0x4B400000u;    // the bits of 1.5 2^23
constexpr float kMagicF = 12582912.0f;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("prompt MXFP4 experts, ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ int act_pos(int v) {
    const int r = v & 3;
    return 8 * ((v & 15) >> 2) + 4 * (r >> 1) + 2 * (r & 1) + (v >> 4);
}

struct Tables {
    int32_t *cnt, *off, *fill, *ts;   // an expert's pairs, its first entry [E + 1], the placement's cursor, its first tile [E + 1]
    int2* tiles;                      // {expert, first entry}
};
size_t tiles_at(int n_expert) { return ((size_t) (4 * n_expert + 2) * 4 + 15) / 16 * 16; }
Tables tables(void* scratch, int n) {
    int32_t* p = static_cast<int32_t*>(scratch);
    return {p, p + n, p + 2 * n + 1, p + 3 * n + 1, reinterpret_cast<int2*>(static_cast<uint8_t*>(scratch) + tiles_at(n))};
}

// A warp a block of 32 values.
__global__ void quantize_kernel(const float* __restrict__ x, int64_t blocks, uint8_t* __restrict__ act) {
    const int64_t b = (int64_t) blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= blocks) return;
    const float v = x[b * 32 + lane];
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float d = am / 127.0f;
    const int q = d > 0.0f ? max(-127, min(127, __float2int_rn(v / d))) : 0;
    int s = q;
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    uint8_t* row = act + (b >> 2) * kARow;
    row[32 * (b & 3) + act_pos(lane)] = (uint8_t) (int8_t) q;
    if (lane == 0) *reinterpret_cast<float2*>(row + kStep + 8 * (b & 3)) = make_float2(d, -(kMagicF + 12.0f * (float) s));
}

__global__ void count_kernel(const int32_t* __restrict__ ids, int64_t n, int E, int32_t* __restrict__ cnt) {
    extern __shared__ int32_t hist[];
    for (int e = threadIdx.x; e < E; e += blockDim.x) hist[e] = 0;
    __syncthreads();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        if ((unsigned) ids[i] < (unsigned) E) atomicAdd(&hist[ids[i]], 1);
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x)
        if (hist[e]) atomicAdd(&cnt[e], hist[e]);
}

// One block, a thread an expert: the prefix sums of the entries and of the tiles.
__global__ void scan_kernel(Tables tb, int E) {
    __shared__ int2 s[1024];
    const int e = threadIdx.x, c = e < E ? tb.cnt[e] : 0, nt = (c + kTile - 1) / kTile;
    s[e] = make_int2(c, nt);
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {
        const int2 v = e >= o ? s[e - o] : make_int2(0, 0);
        __syncthreads();
        s[e] = make_int2(s[e].x + v.x, s[e].y + v.y);
        __syncthreads();
    }
    if (e >= E) return;
    const int o = s[e].x - c, to = s[e].y - nt;
    tb.off[e] = tb.fill[e] = o;
    tb.ts[e] = to;
    for (int i = 0; i < nt; ++i) tb.tiles[to + i] = make_int2(e, o + i * kTile);
    if (e == E - 1) tb.off[E] = s[e].x, tb.ts[E] = s[e].y;
}

__global__ void place_kernel(const int32_t* __restrict__ ids, int64_t n, int k, int E, Tables tb, int32_t* __restrict__ pair,
                             int32_t* __restrict__ tok) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || (unsigned) ids[i] >= (unsigned) E) return;
    const int p = atomicAdd(&tb.fill[ids[i]], 1);
    pair[p] = (int32_t) i;
    tok[p] = (int32_t) (i / k);
}

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((uint32_t) __cvta_generic_to_shared(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ uint32_t prmt(uint32_t lo, uint32_t hi, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lo), "r"(hi), "r"(sel));
    return r;
}
// Eight E2M1 codes as their doubled values plus 12: the low half's four in `a`, the high half's in `b`.
__device__ __forceinline__ void codes8(uint32_t w, uint32_t& a, uint32_t& b) {
    const uint32_t x = w ^ 0x88888888u;
    a = prmt(0x0F0E0D0Cu, 0x18141210u, w) | prmt(0x090A0B0Cu, 0x00040608u, x);
    b = prmt(0x0F0E0D0Cu, 0x18141210u, w >> 16) | prmt(0x090A0B0Cu, 0x00040608u, x >> 16);
}
// Half the E8M0 scale 2^(e - 127) (the values are doubled), subnormal at e < 2.
__device__ __forceinline__ float half_scale(uint32_t e) { return __uint_as_float(e < 2u ? 0x00200000u << e : (e - 1u) << 23); }
// d = A (16 x 32, row) B (32 x 8, column) + the magic bits
__device__ __forceinline__ void mma_s8(uint32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(kMagic));
}

// a / b rounded as the division, for `by` = 1 / b and quotients far from the limits of the format.
__device__ __forceinline__ float quot(float a, float b, float by) {
    const float q = a * by;
    return fmaf(fmaf(-q, b, a), by, q);
}

struct Args {
    const unsigned long long* blobs;
    Tables tb;
    int E;
    const uint8_t* act;
    const int32_t *pair, *tok;
    uint8_t* hidden;
    float* out;
    float cap;
};

// A work item is a tile of up to 128 entries of one expert times 256 of its weight rows; a persistent grid walks them (their
// count is on the device). Warp (wf, wt): weight rows 64 wf.. as four m16 tiles, entries 32 wt.. as four n8 tiles.
template <bool UP>
__global__ void __launch_bounds__(kThreads, 1) expert_kernel(const Args a) {
    constexpr int kSteps = (UP ? kEmbd : kFF) / kStep, kFBlocks = (UP ? kFF : kEmbd) / kWRows;
    constexpr size_t kAct = (size_t) kSteps * kARow;
    extern __shared__ __align__(16) uint8_t smem[];
    int32_t* const rows0 = reinterpret_cast<int32_t*>(smem + kStages * kStage);
    int32_t* srow = rows0;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wf = warp & 3, n0 = 32 * (warp >> 2), items = a.tb.ts[a.E] * kFBlocks;
    struct Item {
        const uint8_t* w = nullptr;   // its weight rows, null past the last item
        int at, row0, ent0, n;
    };
    // The block's first item from `w` on whose expert has down rows here, its entries' activation rows in `rows`.
    const auto find = [&](int w, int32_t* rows) {
        Item it;
        for (; w < items; w += gridDim.x) {
            const int2 tl = a.tb.tiles[w / kFBlocks];
            if (!a.blobs[a.E + tl.x]) continue;
            it.at = w, it.row0 = w % kFBlocks * kWRows, it.ent0 = tl.y, it.n = min(kTile, a.tb.off[tl.x + 1] - tl.y);
            it.w = reinterpret_cast<const uint8_t*>(a.blobs[(UP ? 0 : a.E) + tl.x]) +
                   (UP ? (size_t) it.row0 * kSteps * kWRow : (size_t) (it.row0 / kUnit) * kUnitBytes);
            if (tid < kTile) {
                const int e = it.ent0 + min(tid, it.n - 1);
                rows[tid] = UP ? a.tok[e] : e;
            }
            break;
        }
        return it;
    };
    // stage k of an item's weight and activation rows
    const auto load = [&](const uint8_t* wsrc, const int32_t* srow, int n, int k) {
        uint8_t* st = smem + (k & (kStages - 1)) * kStage;
        if constexpr (!UP) {
            // to [warp's 64 rows][block][16 columns' half][column % 4][lane % 4][lane group] words, then [64 rows][block] scales
            for (int i = tid; i < 2 * (kStep * 4 + 32); i += kThreads) {
                if (i < 2 * kStep * 4) {
                    const int u = i / (kStep * 4), c = i % (kStep * 4) / 4, h = i % 4 / 2;
                    const int to = ((((2 * u + h) * 4 + c / 32) * 2 + c % 32 / 16) * 4 + c % 4) * 4 + c % 16 / 4;
                    cp16(st + 32 * to + 16 * (i & 1),
                         wsrc + u * kUnitBytes + kUnitScales + (size_t) (k * kStep + c) * (kUnit / 2) + 16 * (i & 3));
                } else {
                    const int s = i - 2 * kStep * 4, u = s / 32, b = s % 32 / 8, h = s % 8 / 4;
                    cp16(st + kWRows * kStep / 2 + ((2 * u + h) * 4 + b) * 64 + 16 * (s & 3),
                         wsrc + u * kUnitBytes + (size_t) (4 * k + b) * kUnit + 16 * (s & 7));
                }
            }
        } else {
            // to [8 rows][block][row % 8] pieces of 16 codes, then [row][block] scales
            for (int i = tid; i < kWRows * 4 + kWRows / 4; i += kThreads) {
                if (i < kWRows * 4) {
                    const int r = i >> 2, b = i & 3;
                    cp16(st + (((r >> 3) * 4 + b) * 8 + (r & 7)) * 16,
                         wsrc + (r / kUpUnit) * kUpUnitBytes + kUpUnitScales + ((size_t) (k * kUpUnit + r % kUpUnit) * 4 + b) * 16);
                } else {
                    const int q = i - kWRows * 4, per = kUpUnit / 4;
                    cp16(st + kWRows * kStep / 2 + 16 * q, wsrc + (q / per) * kUpUnitBytes + (size_t) k * kUpUnit * 4 + 16 * (q % per));
                }
            }
        }
        for (int i = tid; i < n * (kARow / 16); i += kThreads) {
            const int r = i / (kARow / 16), c = i % (kARow / 16);
            cp16(st + kWRows * kWRow + r * kARow + 16 * c, a.act + (size_t) srow[r] * kAct + (size_t) k * kARow + 16 * c);
        }
    };
    static_assert(kSteps % kStages == 0);
    const float by_cap = 1.0f / a.cap;
    Item it = find(blockIdx.x, srow);
    __syncthreads();
    if (it.w) load(it.w, srow, it.n, 0);
    cp_commit();
    while (it.w) {
        // an item's last stage loads the next one's first
        int32_t* const then = srow == rows0 ? rows0 + kTile : rows0;
        const Item next = find(it.at + gridDim.x, then);
        const int row0 = it.row0, ent0 = it.ent0, n = it.n;
        float acc[4][4][4] = {};
        for (int k = 0; k < kSteps; ++k) {
            if (k + 1 < kSteps) load(it.w, srow, n, k + 1);
            else if (next.w) load(next.w, then, next.n, 0);
            cp_commit();
            cp_wait<1>();
            __syncthreads();
            if (n0 < n) {
                const uint8_t* st = smem + (k & (kStages - 1)) * kStage;
                const uint8_t* sa = st + kWRows * kWRow + n0 * kARow;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint2 bq[4];
                    float2 sc[4][2];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (n0 + 8 * j >= n) break;   // warp-uniform
                        bq[j] = *reinterpret_cast<const uint2*>(sa + (8 * j + g) * kARow + 32 * ks + 8 * t);
                        sc[j][0] = *reinterpret_cast<const float2*>(sa + (8 * j + 2 * t) * kARow + kStep + 8 * ks);
                        sc[j][1] = *reinterpret_cast<const float2*>(sa + (8 * j + 2 * t + 1) * kARow + kStep + 8 * ks);
                    }
                    uint32_t two[2][4];   // down: the tiles i and i + 1
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t ar[4];
                        float dw[2];
                        if constexpr (!UP) {
                            if ((i & 1) == 0) {
                                const uint8_t* p = st + ((wf * 4 + ks) * 32 + t) * 32 + 4 * g;
#pragma unroll
                                for (int r = 0; r < 2; ++r) {
                                    const auto word = [&](int b, int c) {
                                        return *reinterpret_cast<const uint32_t*>(p + ((b * 4 + c) * 4) * 32);
                                    };
                                    const uint32_t sel = i == 0 ? 0x5140u : 0x7362u;   // two rows' bytes of two columns
                                    const uint32_t x = prmt(word(0, 2 * r), word(1, 2 * r), sel);
                                    const uint32_t y = prmt(word(0, 2 * r + 1), word(1, 2 * r + 1), sel);
#pragma unroll
                                    for (int half = 0; half < 2; ++half) {
                                        uint32_t lo, hi;
                                        codes8(prmt(x, y, half == 0 ? 0x5410u : 0x7632u), lo, hi);
                                        two[0][2 * r + half] = prmt(lo, hi, 0x6420u);
                                        two[1][2 * r + half] = prmt(lo, hi, 0x7531u);
                                    }
                                }
                            }
#pragma unroll
                            for (int q = 0; q < 4; ++q) ar[q] = two[i & 1][q];
                            const uint8_t* z = st + kWRows * kStep / 2 + (wf * 4 + ks) * 64 + 32 * (g >> 2) + 16 * (i & 1) +
                                               4 * (g & 3) + (i & 2);
                            dw[0] = half_scale(z[0]), dw[1] = half_scale(z[1]);
                        } else {
#pragma unroll
                            for (int half = 0; half < 2; ++half) {
                                const int r8 = 8 * wf + 2 * i + half;
                                codes8(*reinterpret_cast<const uint32_t*>(st + ((r8 * 4 + ks) * 8 + g) * 16 + 4 * t), ar[half], ar[2 + half]);
                                dw[half] = half_scale(st[kWRows * kStep / 2 + (r8 * 8 + g) * 4 + ks]);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (n0 + 8 * j >= n) break;
                            uint32_t d[4];
                            mma_s8(d, ar, bq[j].x, bq[j].y);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const float2 z = sc[j][q & 1];
                                acc[i][j][q] = fmaf(dw[q >> 1], z.x * (__uint_as_float(d[q]) + z.y), acc[i][j][q]);
                            }
                        }
                    }
                }
            }
            __syncthreads();   // the stage is free for the load after the next
        }
        it = next, srow = then;
        if (n0 >= n) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (n0 + 8 * j >= n) break;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int r = n0 + 8 * j + 2 * t + c;
                if constexpr (UP) {
                    // values 16 (i & 1) + 8 half + g of hidden block 2 wf + (i >> 1): eight lanes hold a block
                    float h[2][4], am[2], d[2];
                    uint32_t near = 0, far = 0, sum = 0;   // a half a block b: this lane's values g, g + 16; 8 + g, 24 + g; their sum
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        am[b] = 0.0f;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float v = fmaxf(a.cap * tanhf(quot(acc[2 * b + (i >> 1)][j][2 * (i & 1) + c], a.cap, by_cap)), 0.0f);
                            h[b][i] = v * v;
                            am[b] = fmaxf(am[b], h[b][i]);
                        }
#pragma unroll
                        for (int o = 4; o < 32; o <<= 1) am[b] = fmaxf(am[b], __shfl_xor_sync(0xffffffffu, am[b], o));
                        d[b] = quot(am[b], 127.0f, 1.0f / 127.0f);
                        const float by = d[b] > 0.0f ? 1.0f / d[b] : 0.0f;
                        uint32_t q[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) q[i] = (uint32_t) min(127, __float2int_rn(quot(h[b][i], d[b], by)));
                        near |= (q[0] | q[2] << 8) << (16 * b);
                        far |= (q[1] | q[3] << 8) << (16 * b);
                        sum += (q[0] + q[1] + q[2] + q[3]) << (16 * b);
                    }
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                    // two neighbours' values make a word of act_pos's order: the even one's of the near half, the odd one's of the far
                    const uint32_t got = __shfl_xor_sync(0xffffffffu, g & 1 ? near : far, 4);
                    if (r >= n) continue;
                    const int hb = row0 / 32 + 2 * wf, at = g & 1 ? 14 + 2 * g : 2 * g;
                    const uint32_t lo = g & 1 ? got : near, hi = g & 1 ? far : got;
                    uint8_t* row = a.hidden + (size_t) (ent0 + r) * (kFF / kStep * kARow) + (size_t) (hb >> 2) * kARow;
                    *reinterpret_cast<uint32_t*>(row + 32 * (hb & 3) + at) = prmt(lo, hi, 0x5410u);
                    *reinterpret_cast<uint32_t*>(row + 32 * (hb & 3) + 32 + at) = prmt(lo, hi, 0x7632u);
                    if (g == 0)
                        *reinterpret_cast<float4*>(row + kStep + 8 * (hb & 3)) =
                            make_float4(d[0], -(kMagicF + 12.0f * (float) (sum & 0xffffu)), d[1], -(kMagicF + 12.0f * (float) (sum >> 16)));
                } else if (r < n) {
                    float* o = a.out + (size_t) a.pair[ent0 + r] * kEmbd + row0 + 64 * wf + g;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        o[16 * i] = acc[i][j][c];
                        o[16 * i + 8] = acc[i][j][2 + c];
                    }
                }
            }
        }
    }
}

int multiprocessors() {
    int dev = 0, n = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    return std::max(n, 1);
}

template <bool UP>
void launch(const Args& a, int64_t tiles, cudaStream_t s) {
    static const bool ok = cudaFuncSetAttribute(expert_kernel<UP>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) == cudaSuccess;
    if (!ok) throw std::runtime_error("prompt MXFP4 experts: shared memory");
    const int64_t items = tiles * (UP ? kFF : kEmbd) / kWRows;
    expert_kernel<UP><<<(unsigned) std::min<int64_t>(items, multiprocessors()), kThreads, kSmem, s>>>(a);
    check(UP ? "up" : "down");
}

}  // namespace

bool supported(const Shape& s) { return s.n_embd == kEmbd && s.n_ff == kFF && s.cap > 0.0f; }

size_t act_bytes(int64_t rows, int64_t cols) { return (size_t) rows * (size_t) (cols / kStep) * kARow; }

void quantize_act(const float* x, int64_t rows, int64_t cols, void* act, void* stream) {
    if (rows <= 0) return;
    const int64_t blocks = rows * (cols / 32);
    quantize_kernel<<<(unsigned) ((blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(x, blocks, static_cast<uint8_t*>(act));
    check("activations");
}

size_t group_bytes(int64_t pairs, int n_expert) {
    return tiles_at(n_expert) + ((size_t) (pairs + kTile - 1) / kTile + (size_t) n_expert) * sizeof(int2);
}

void group(const int32_t* ids, int64_t pairs, int k, int n_expert, void* scratch, int32_t* pair, int32_t* tok, void* stream) {
    if (n_expert < 1 || n_expert > 1024) throw std::invalid_argument("prompt MXFP4 experts: 1 to 1024 experts");
    if (pairs <= 0) return;
    const auto s = static_cast<cudaStream_t>(stream);
    const Tables tb = tables(scratch, n_expert);
    cudaMemsetAsync(tb.cnt, 0, (size_t) n_expert * 4, s);
    count_kernel<<<(unsigned) std::min<int64_t>((pairs + 1023) / 1024, 512), 1024, (size_t) n_expert * 4, s>>>(ids, pairs, n_expert, tb.cnt);
    scan_kernel<<<1, (unsigned) ((n_expert + 31) / 32 * 32), 0, s>>>(tb, n_expert);
    place_kernel<<<(unsigned) ((pairs + 255) / 256), 256, 0, s>>>(ids, pairs, k, n_expert, tb, pair, tok);
    check("grouping");
}

void experts(const Shape& sh, const unsigned long long* blobs, int n_expert, int64_t pairs, const void* scratch,
             const int32_t* pair, const int32_t* tok, const void* lat, void* hidden, float* out, void* stream) {
    if (!supported(sh)) throw std::invalid_argument("prompt MXFP4 experts: a shape without a kernel");
    if (pairs <= 0) return;
    const auto s = static_cast<cudaStream_t>(stream);
    Args a{};
    a.blobs = blobs;
    a.tb = tables(const_cast<void*>(scratch), n_expert);
    a.E = n_expert;
    a.act = static_cast<const uint8_t*>(lat);
    a.pair = pair;
    a.tok = tok;
    a.hidden = static_cast<uint8_t*>(hidden);
    a.out = out;
    a.cap = sh.cap;
    const int64_t tiles = (pairs + kTile - 1) / kTile + n_expert;
    launch<true>(a, tiles, s);
    a.act = static_cast<const uint8_t*>(hidden);
    launch<false>(a, tiles, s);
}

}  // namespace qwada::prefill::mxfp4
